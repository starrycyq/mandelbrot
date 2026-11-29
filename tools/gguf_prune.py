"""
GGUF Layer Pruner v2 - 从 GGUF 文件中物理删除指定层
====================================================

修复版：用实际偏移差算 tensor 大小，输出到不同文件避免冲突

用法:
  python gguf_prune.py <input.gguf> <output.gguf> <layer> [layer ...]
  python gguf_prune.py model-q4km.gguf pruned.gguf 10        # 移除 L10
"""
import struct, sys, os

GGUF_MAGIC = b'GGUF'
ALIGN = 32


def read_string(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')


def write_string(f, s):
    d = s.encode('utf-8')
    f.write(struct.pack('<Q', len(d)))
    f.write(d)


# GGUF value type codes
# 0=u8, 1=i8, 2=u16, 3=i16, 4=u32, 5=i32, 6=f32, 7=bool, 8=string, 9=array, 10=u64, 11=i64, 12=f64
PACK = {
    0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2),
    4: ('<I', 4), 5: ('<i', 4), 6: ('<f', 4), 7: ('<?', 1),
    10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8),
}


def read_value(f, vtype):
    if vtype in PACK:
        fmt, sz = PACK[vtype]
        return struct.unpack(fmt, f.read(sz))[0], None
    if vtype == 8:  # string
        return read_string(f), None
    if vtype == 9:  # array
        atype = struct.unpack('<I', f.read(4))[0]
        count = struct.unpack('<Q', f.read(8))[0]
        vals = [read_value(f, atype)[0] for _ in range(count)]
        return vals, atype
    return None, None


def write_value(f, vtype, value, atype=None):
    if vtype in PACK:
        fmt, sz = PACK[vtype]
        f.write(struct.pack(fmt, value))
    elif vtype == 8:
        write_string(f, value)
    elif vtype == 9:
        if atype is None:
            atype = 4
        f.write(struct.pack('<I', atype))
        f.write(struct.pack('<Q', len(value)))
        for v in value:
            write_value(f, atype, v)


def parse_gguf(path):
    """Parse GGUF, return (file, version, metadata_list, tensor_list, data_start)"""
    f = open(path, 'rb')

    if f.read(4) != GGUF_MAGIC:
        raise ValueError(f"Not GGUF: {path}")

    version = struct.unpack('<I', f.read(4))[0]
    tensor_count = struct.unpack('<Q', f.read(8))[0]
    kv_count = struct.unpack('<Q', f.read(8))[0]

    meta = []
    for _ in range(kv_count):
        key = read_string(f)
        vtype_raw = f.read(4)
        vtype = struct.unpack('<I', vtype_raw)[0]
        value, atype = read_value(f, vtype)
        meta.append({'key': key, 'vtype': vtype, 'value': value, 'atype': atype})

    tensors = []
    for _ in range(tensor_count):
        name = read_string(f)
        ndim = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(ndim)]
        dtype = struct.unpack('<I', f.read(4))[0]
        offset = struct.unpack('<Q', f.read(8))[0]
        tensors.append({'name': name, 'ndim': ndim, 'dims': dims, 'dtype': dtype, 'offset': offset})

    header_end = f.tell()
    data_start = (header_end + ALIGN - 1) & ~(ALIGN - 1)

    return f, version, meta, tensors, data_start


def prune_gguf(input_path, output_path, remove_layers):
    f, version, meta, tensors, data_start = parse_gguf(input_path)
    input_size = os.path.getsize(input_path)

    # Sort by disk offset to get actual byte ranges
    sorted_t = sorted(tensors, key=lambda t: t['offset'])

    # Compute actual size of each tensor from offset gaps
    for i, t in enumerate(sorted_t):
        t['orig_idx'] = i
        if i + 1 < len(sorted_t):
            t['byte_size'] = sorted_t[i + 1]['offset'] - t['offset']
        else:
            t['byte_size'] = input_size - (data_start + t['offset'])
        # Round up to ALIGN for next offset calculation
        t['byte_size_aligned'] = (t['byte_size'] + ALIGN - 1) & ~(ALIGN - 1)

    # Filter: keep tensors not in removed layers
    keep = []
    removed_names = []
    for t in tensors:
        name = t['name']
        removed = False
        for l in remove_layers:
            if f"blk.{l}." in name:
                removed = True
                removed_names.append(name)
                break
        if not removed:
            keep.append(dict(t))  # COPY to avoid modifying original

    print(f"  Removing {len(removed_names)} tensors for layers {remove_layers}:")
    for n in removed_names:
        print(f"    - {n}")

    # Save original names before renaming
    for t in keep:
        t['orig_name'] = t['name']

    # Rename layers above the removed ones
    for t in keep:
        name = t['name']
        if 'blk.' in name:
            parts = name.split('blk.')
            if len(parts) == 2:
                rest = parts[1]
                dot = rest.find('.')
                if dot > 0:
                    n = int(rest[:dot])
                    for l in sorted(remove_layers, reverse=True):
                        if n > l:
                            n -= 1
                    t['name'] = f"blk.{n}.{rest[dot + 1:]}"

    print(f"\n  Kept {len(keep)} tensors ({len(tensors) - len(keep)} removed)")
    print(f"  First 3 renamed: {keep[1]['name']}, {keep[2]['name']}, {keep[3]['name']}...")

    # Mark removed tensors in sorted list
    for t in sorted_t:
        t['removed'] = any(f"blk.{l}." in t['name'] for l in remove_layers)

    # Build orig_name → byte_size from sorted list
    name_to_bytesize = {}
    for t in sorted_t:
        name_to_bytesize[t['name']] = t['byte_size']

    # Assign new offsets based on original sorted order (skipping removed)
    cur = 0
    orig_name_to_new_off = {}
    for t in sorted_t:
        if not t['removed']:
            orig_name_to_new_off[t['name']] = cur
            cur += t['byte_size_aligned']
    total_data = cur

    # Set new offset on each keep tensor
    for t in keep:
        t['new_offset'] = orig_name_to_new_off[t['orig_name']]
        t['byte_size'] = name_to_bytesize[t['orig_name']]

    # --- Write new GGUF ---
    print(f"\n  Writing to {output_path} ...")
    out = open(output_path, 'wb')

    # Header
    out.write(GGUF_MAGIC)
    out.write(struct.pack('<I', version))
    out.write(struct.pack('<Q', len(keep)))       # new tensor count
    out.write(struct.pack('<Q', len(meta)))        # same KV count

    # Metadata (update block_count)
    for m in meta:
        write_string(out, m['key'])
        out.write(struct.pack('<I', m['vtype']))
        val = m['value']
        if '.block_count' in m['key'] and isinstance(val, int):
            val = val - len(remove_layers)
        write_value(out, m['vtype'], val, m.get('atype'))

    # Tensor info with new offsets
    for t in keep:
        write_string(out, t['name'])
        out.write(struct.pack('<I', t['ndim']))
        for d in t['dims']:
            out.write(struct.pack('<Q', d))
        out.write(struct.pack('<I', t['dtype']))
        out.write(struct.pack('<Q', t['new_offset']))

    # Pad to 32-byte alignment
    pos = out.tell()
    pad = (ALIGN - pos % ALIGN) % ALIGN
    if pad:
        out.write(b'\x00' * pad)
    new_data_start = out.tell()

    # Copy tensor data in smaller chunks to avoid MemoryError
    close_input = True
    fpath = input_path
    f.close()
    fin = open(fpath, 'rb')

    print(f"  Copying {len(keep)} tensors ...")
    chunk = 8 * 1024 * 1024  # 8MB chunks

    for t in sorted_t:
        if t['removed']:
            continue
        orig_off = data_start + t['offset']
        new_off = new_data_start + orig_name_to_new_off[t['name']]
        size = t['byte_size']

        out.seek(new_off)
        fin.seek(orig_off)

        copied = 0
        while copied < size:
            n = min(chunk, size - copied)
            data = fin.read(n)
            out.write(data)
            copied += n

    fin.close()

    # Truncate to correct size
    final_size = new_data_start + total_data
    out.truncate(final_size)
    out.close()

    old_mb = os.path.getsize(input_path) >> 20
    new_mb = os.path.getsize(output_path) >> 20
    print(f"\n  Done! {old_mb} MB → {new_mb} MB (saved {old_mb - new_mb} MB, {100*(old_mb - new_mb)/old_mb:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python gguf_prune.py <input.gguf> <output.gguf> <layer...>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    layers = [int(x) for x in sys.argv[3:]]

    print("=" * 60)
    print(f"GGUF Layer Pruner v2")
    print(f"  Input:  {input_path}")
    print(f"  Output: {output_path}")
    print(f"  Remove: layers {layers}")
    print("=" * 60)

    prune_gguf(input_path, output_path, layers)
