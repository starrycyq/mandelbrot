import mmap, struct, os, sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
filepath = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_root, "models", "Qwen2.5-14B-Instruct-Q4_K_M.gguf")

# GGUF v3 value types
# 0:uint8 1:int8 2:uint16 3:int16 4:uint32 5:int32
# 6:float32 7:bool 8:string 9:array
# 10:uint64 11:int64 12:float64

def skip_value(mm, val_type, pos):
    if val_type <= 5: return pos + (1 if val_type <= 1 else 2 if val_type <= 3 else 4)
    elif val_type == 6: return pos + 4
    elif val_type == 7: return pos + 1
    elif val_type == 8:
        slen = struct.unpack_from('<Q', mm, pos)[0]
        return pos + 8 + slen
    elif val_type == 9:
        atype = struct.unpack_from('<I', mm, pos)[0]
        alen = struct.unpack_from('<Q', mm, pos + 4)[0]
        pos += 12
        for _ in range(alen):
            pos = skip_value(mm, atype, pos)
        return pos
    elif val_type <= 12: return pos + 8
    else: return pos + 4

with open(filepath, 'rb') as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    pos = 0
    magic = struct.unpack_from('<I', mm, pos)[0]; pos += 4
    version = struct.unpack_from('<I', mm, pos)[0]; pos += 4
    n_tensors = struct.unpack_from('<Q', mm, pos)[0]; pos += 8
    n_kv = struct.unpack_from('<Q', mm, pos)[0]; pos += 8

    print(f"magic={magic:#x} version={version} n_tensors={n_tensors} n_kv={n_kv}")

    for i in range(n_kv):
        key_len = struct.unpack_from('<Q', mm, pos)[0]; pos += 8
        if key_len > 1000000:
            print(f"  KV[{i}]: key_len={key_len} TOO LARGE at offset {pos-8}")
            break
        key = mm[pos:pos+key_len].decode('utf-8'); pos += key_len
        val_type = struct.unpack_from('<I', mm, pos)[0]; pos += 4

        if val_type == 8:
            slen = struct.unpack_from('<Q', mm, pos)[0]; pos += 8
            s = mm[pos:pos+slen].decode('utf-8', errors='replace')
            print(f"  KV[{i}]: {key}={s[:60]}")
            pos += slen
        elif val_type == 9:
            atype = struct.unpack_from('<I', mm, pos)[0]
            alen = struct.unpack_from('<Q', mm, pos + 4)[0]
            print(f"  KV[{i}]: {key}=array[type={atype}, len={alen}]")
            pos += 12
            for _ in range(alen):
                pos = skip_value(mm, atype, pos)
        else:
            pos = skip_value(mm, val_type, pos)
            print(f"  KV[{i}]: {key}")

    print(f"\nMetadata end at offset {pos}")

    # Now read tensor infos
    tensor_infos = []
    for _ in range(n_tensors):
        name_len = struct.unpack_from('<Q', mm, pos)[0]; pos += 8
        name = mm[pos:pos+name_len].decode('utf-8'); pos += name_len
        ndim = struct.unpack_from('<I', mm, pos)[0]; pos += 4
        ne = []
        for _ in range(ndim):
            ne.append(struct.unpack_from('<Q', mm, pos)[0]); pos += 8
        while len(ne) < 4:
            ne.append(1)
        dtype = struct.unpack_from('<I', mm, pos)[0]; pos += 4
        offset = struct.unpack_from('<Q', mm, pos)[0]; pos += 8
        tensor_infos.append((name, ne, dtype))

    mm.close()

def gpu_size(ne, dtype):
    sz = ne[0] * ne[1]
    if dtype == 0: sz *= 4
    elif dtype == 12: sz = (sz + 255) // 256 * 144
    elif dtype == 14: sz = (sz + 255) // 256 * 210
    elif dtype == 6: sz = (sz + 31) // 32 * 22
    elif dtype == 8: sz = (sz + 31) // 32 * 34
    else: sz *= 4
    return sz

from collections import defaultdict
layer_sizes = defaultdict(int)
emb_sz = out_sz = 0
total_non_layer = 0

print("\n=== Non-layer tensors ===")
for name, ne, dtype in tensor_infos:
    sz = gpu_size(ne, dtype)
    if name.startswith('blk.'):
        layer_num = int(name.split('.')[1])
        layer_sizes[layer_num] += sz
    else:
        print(f'  {name}: ne={ne[0]}x{ne[1]}, type={dtype}, gpu={sz/1048576:.1f} MB')
        total_non_layer += sz
        if name == 'token_embd.weight': emb_sz = sz
        elif name == 'output.weight': out_sz = sz

print(f"\n  Total non-layer: {total_non_layer/1048576:.1f} MB")
print(f"  emb_sz: {emb_sz/1048576:.1f} MB  out_sz: {out_sz/1048576:.1f} MB")

total_layer = sum(layer_sizes.values())
max_l = max(layer_sizes.values())

print(f"\n=== Layer sizes ===")
for l, sz in sorted(layer_sizes.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f'  layer {l}: {sz/1048576:.1f} MB')
print(f'  MAX: {max_l/1048576:.1f} MB ({max_l} bytes)')
print(f'  MIN: {min(layer_sizes.values())/1048576:.1f} MB')
print(f'  AVG: {total_layer/len(layer_sizes)/1048576:.1f} MB')
print(f'  Total all layers: {total_layer/1048576:.1f} MB')
print(f'  Num layers: {len(layer_sizes)}')
print(f'\n  Total all tensors: {(total_layer+total_non_layer)/1048576:.1f} MB')
print(f'  File size: {fs/1073741824:.2f} GB')

# Compute max layers that fit in GPU
safety_margin = 512 * 1024 * 1024  # 512MB
q8_sz = ((13824 + 31) // 32) * 34 * 256
mandatory = emb_sz + out_sz + q8_sz
small_bufs = 13824 * 4 * 3 + 5120 * 4 * 3 + 152064 * 4 + 48 * 256 * 512 * 2 * 2

print(f"\n=== Memory budget (GTX 1650 4GB) ===")
print(f"  small_bufs: {small_bufs/1048576:.1f} MB")
print(f"  q8_buf: {q8_sz/1048576:.1f} MB")
print(f"  mandatory(emb+out+q8): {mandatory/1048576:.1f} MB")
# Assume 3.5GB free
for max_layers_gpu in [20, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5]:
    layer_buf = max_layers_gpu * max_l
    total = small_bufs + layer_buf + mandatory + safety_margin
    fit = total < 3.8 * 1024 * 1024 * 1024  # 3.8 GB usable
    print(f"  max_layers_gpu={max_layers_gpu}: layer_buf={layer_buf/1048576:.1f}MB total={total/1048576:.1f}MB {'FITS' if fit else 'TOO BIG'}")
