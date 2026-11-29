"""
权重知识提取器 - 实用版
======================

功能：
1. 提取指定 token 的 embedding
2. 寻找语义相似的 token
3. 分析 token 的语义关系
4. 从权重直接生成内容
"""

import struct
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

class Q4KBlock:
    """Q4_K 量化块"""
    
    @staticmethod
    def dequantize(blk_data: bytes) -> np.ndarray:
        d = np.frombuffer(blk_data[0:2], dtype=np.float16)[0]
        dmin = np.frombuffer(blk_data[2:4], dtype=np.float16)[0]
        sc = np.frombuffer(blk_data[4:20], dtype=np.uint8)
        qs = np.frombuffer(blk_data[16:144], dtype=np.uint8)
        
        result = np.zeros(256, dtype=np.float32)
        
        for sg in range(8):
            s00 = (sc[2 * sg] & 0xF) - 8
            s01 = (sc[2 * sg + 1] & 0xF) - 8
            s10 = (sc[2 * sg] >> 4) - 8
            s11 = (sc[2 * sg + 1] >> 4) - 8
            
            for j in range(4):
                b = qs[sg * 16 + j]
                x0, x1 = (b & 0xF), (b >> 4)
                idx = sg * 32 + 2 * j
                result[idx] = d * x0 - dmin * s00
                result[idx + 1] = d * x1 - dmin * s00
            
            for j in range(4):
                b = qs[sg * 16 + 4 + j]
                x0, x1 = (b & 0xF), (b >> 4)
                idx = sg * 32 + 8 + 2 * j
                result[idx] = d * x0 - dmin * s01
                result[idx + 1] = d * x1 - dmin * s01
            
            for j in range(4):
                b = qs[sg * 16 + 8 + j]
                x0, x1 = (b & 0xF), (b >> 4)
                idx = sg * 32 + 16 + 2 * j
                result[idx] = d * x0 - dmin * s10
                result[idx + 1] = d * x1 - dmin * s10
            
            for j in range(4):
                b = qs[sg * 16 + 12 + j]
                x0, x1 = (b & 0xF), (b >> 4)
                idx = sg * 32 + 24 + 2 * j
                result[idx] = d * x0 - dmin * s11
                result[idx + 1] = d * x1 - dmin * s11
        
        return result

class WeightKnowledgeExtractor:
    """权重知识提取器"""
    
    def __init__(self, gguf_path: str):
        self.gguf_path = gguf_path
        self.metadata = {}
        self.tensors = {}
        self.tokenizer = None
        self.file = None
        self.embedding_cache = {}
        self.vocab = {}
        
        self._parse_gguf()
        self._load_tokenizer()
        self._build_vocab()
    
    def _parse_gguf(self):
        """解析 GGUF 文件"""
        self.file = open(self.gguf_path, 'rb')
        
        magic = self.file.read(4)
        if magic != b'GGUF':
            raise ValueError("Not a GGUF file")
        
        version = struct.unpack('<I', self.file.read(4))[0]
        tensor_count = struct.unpack('<Q', self.file.read(8))[0]
        metadata_kv_count = struct.unpack('<Q', self.file.read(8))[0]
        
        for i in range(metadata_kv_count):
            key = self._read_string()
            vtype = struct.unpack('<I', self.file.read(4))[0]
            value = self._read_value(vtype)
            self.metadata[key] = value
        
        for i in range(tensor_count):
            name = self._read_string()
            n_dims = struct.unpack('<I', self.file.read(4))[0]
            dims = [struct.unpack('<Q', self.file.read(8))[0] for _ in range(n_dims)]
            dtype = struct.unpack('<I', self.file.read(4))[0]
            offset = struct.unpack('<Q', self.file.read(8))[0]
            self.tensors[name] = {'dims': dims, 'dtype': dtype, 'offset': offset}
        
        self.data_start = self.file.tell()
        self.data_start_aligned = (self.data_start + 31) & ~31
    
    def _read_string(self) -> str:
        length = struct.unpack('<Q', self.file.read(8))[0]
        return self.file.read(length).decode('utf-8')
    
    def _read_value(self, vtype: int):
        if vtype == 0: return struct.unpack('<B', self.file.read(1))[0]
        elif vtype == 1: return struct.unpack('<b', self.file.read(1))[0]
        elif vtype == 2: return struct.unpack('<H', self.file.read(2))[0]
        elif vtype == 3: return struct.unpack('<h', self.file.read(2))[0]
        elif vtype == 4: return struct.unpack('<I', self.file.read(4))[0]
        elif vtype == 5: return struct.unpack('<i', self.file.read(4))[0]
        elif vtype == 6: return struct.unpack('<f', self.file.read(4))[0]
        elif vtype == 7: return struct.unpack('<?', self.file.read(1))[0]
        elif vtype == 8: return self._read_string()
        elif vtype == 9:
            atype = struct.unpack('<I', self.file.read(4))[0]
            count = struct.unpack('<Q', self.file.read(8))[0]
            return [self._read_value(atype) for _ in range(count)]
        else:
            self.file.read(4)
            return None
    
    def _load_tokenizer(self):
        """加载 tokenizer"""
        tokenizer_path = Path(self.gguf_path).parent.parent / "mandelbrot" / "tokenizer.json"
        if tokenizer_path.exists():
            with open(tokenizer_path, 'r', encoding='utf-8') as f:
                self.tokenizer = json.load(f)
    
    def _build_vocab(self):
        """构建词汇表"""
        if self.tokenizer and 'tokens' in self.tokenizer:
            for i, token in enumerate(self.tokenizer['tokens']):
                try:
                    text = token.encode('utf-8').decode('utf-8')
                    self.vocab[i] = text
                except:
                    self.vocab[i] = f"#{i}"
    
    def get_token_text(self, token_id: int) -> str:
        """获取 token 的文本"""
        if token_id in self.vocab:
            return self.vocab[token_id]
        return f"#{token_id}"
    
    def find_token_by_text(self, text: str) -> List[int]:
        """根据文本查找 token ID"""
        results = []
        for token_id, token_text in self.vocab.items():
            if text.lower() in token_text.lower():
                results.append((token_id, token_text))
        return results[:10]
    
    def extract_token_embedding(self, token_id: int, use_cache: bool = True) -> np.ndarray:
        """提取 token embedding"""
        if use_cache and token_id in self.embedding_cache:
            return self.embedding_cache[token_id]
        
        emb_info = self.tensors.get('token_embd.weight')
        if not emb_info:
            raise ValueError("token_embd.weight not found")
        
        hidden_dim = emb_info['dims'][0]
        base_offset = emb_info['offset']
        
        blocks_per_token = (hidden_dim + 255) // 256
        bytes_per_block = 144
        
        token_offset = self.data_start_aligned + base_offset + token_id * blocks_per_token * bytes_per_block
        
        embedding = np.zeros(hidden_dim, dtype=np.float32)
        
        for block_idx in range(blocks_per_token):
            self.file.seek(token_offset + block_idx * bytes_per_block)
            blk_data = self.file.read(bytes_per_block)
            dequant_values = Q4KBlock.dequantize(blk_data)
            
            start_idx = block_idx * 256
            end_idx = min(start_idx + 256, hidden_dim)
            embedding[start_idx:end_idx] = dequant_values[:end_idx - start_idx]
        
        if use_cache:
            self.embedding_cache[token_id] = embedding
        
        return embedding
    
    def compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def find_similar_tokens(self, text: str, top_k: int = 10, sample_size: int = 10000):
        """寻找与文本相似的 token"""
        print(f"\n=== 寻找与 '{text}' 相似的 token ===")
        
        candidates = self.find_token_by_text(text)
        if not candidates:
            print(f"未找到包含 '{text}' 的 token")
            return []
        
        print(f"找到 {len(candidates)} 个候选 token:")
        for token_id, token_text in candidates:
            print(f"  - {token_id}: {token_text}")
        
        target_token_id = candidates[0][0]
        target_emb = self.extract_token_embedding(target_token_id)
        
        print(f"\n使用 token {target_token_id} ('{self.get_token_text(target_token_id)}') 作为目标")
        print(f"采样 {sample_size} 个 token 进行比较...")
        
        step = max(1, 152064 // sample_size)
        sample_tokens = list(range(0, 152064, step))[:sample_size]
        
        similarities = []
        for i, token_id in enumerate(sample_tokens):
            if i % 2000 == 0:
                print(f"  处理进度: {i}/{len(sample_tokens)}")
            
            emb = self.extract_token_embedding(token_id)
            sim = self.compute_similarity(target_emb, emb)
            similarities.append((token_id, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nTop {top_k} 相似 token:")
        for i, (token_id, sim) in enumerate(similarities[:top_k]):
            print(f"  {i+1}. [{token_id}] {self.get_token_text(token_id)}: {sim:.4f}")
        
        return similarities[:top_k]
    
    def analyze_token_relationship(self, token_id1: int, token_id2: int):
        """分析两个 token 的关系"""
        print(f"\n=== Token 关系分析 ===")
        
        text1 = self.get_token_text(token_id1)
        text2 = self.get_token_text(token_id2)
        
        print(f"Token 1: [{token_id1}] {text1}")
        print(f"Token 2: [{token_id2}] {text2}")
        
        emb1 = self.extract_token_embedding(token_id1)
        emb2 = self.extract_token_embedding(token_id2)
        
        sim = self.compute_similarity(emb1, emb2)
        print(f"\n相似度: {sim:.4f}")
        
        diff = emb1 - emb2
        diff_norm = np.linalg.norm(diff)
        print(f"向量距离: {diff_norm:.4f}")
        
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        print(f"向量模长: {norm1:.4f} vs {norm2:.4f}")
    
    def explore_semantic_space(self, center_token_id: int, radius: float = 0.3, sample_size: int = 5000):
        """探索语义空间"""
        print(f"\n=== 探索语义空间 ===")
        print(f"中心 token: [{center_token_id}] {self.get_token_text(center_token_id)}")
        print(f"相似度阈值: {radius}")
        
        center_emb = self.extract_token_embedding(center_token_id)
        
        step = max(1, 152064 // sample_size)
        sample_tokens = list(range(0, 152064, step))[:sample_size]
        
        nearby_tokens = []
        for i, token_id in enumerate(sample_tokens):
            if i % 2000 == 0:
                print(f"  处理进度: {i}/{len(sample_tokens)}")
            
            emb = self.extract_token_embedding(token_id)
            sim = self.compute_similarity(center_emb, emb)
            
            if sim >= radius:
                nearby_tokens.append((token_id, sim))
        
        nearby_tokens.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n找到 {len(nearby_tokens)} 个相似度 >= {radius} 的 token:")
        for i, (token_id, sim) in enumerate(nearby_tokens[:20]):
            print(f"  {i+1}. [{token_id}] {self.get_token_text(token_id)}: {sim:.4f}")
        
        return nearby_tokens
    
    def close(self):
        """关闭文件"""
        if self.file:
            self.file.close()

def interactive_mode():
    """交互模式"""
    print("=" * 70)
    print("权重知识提取器 - 交互模式")
    print("=" * 70)
    
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gguf_path = os.path.join(_root, "models", "qwen2.5-7b-instruct-q4_k_m.gguf")
    
    print(f"\n加载模型: {gguf_path}")
    extractor = WeightKnowledgeExtractor(gguf_path)
    
    print(f"\n模型信息:")
    print(f"  张量数量: {len(extractor.tensors)}")
    print(f"  词汇表大小: {len(extractor.vocab)}")
    
    while True:
        print("\n" + "=" * 70)
        print("命令:")
        print("  1. find <文本>         - 寻找相似的 token")
        print("  2. relate <id1> <id2>  - 分析两个 token 的关系")
        print("  3. explore <id>        - 探索语义空间")
        print("  4. search <文本>       - 搜索 token")
        print("  5. quit                - 退出")
        print("=" * 70)
        
        cmd = input("\n请输入命令: ").strip()
        
        if cmd.startswith("find "):
            text = cmd[5:].strip()
            extractor.find_similar_tokens(text, top_k=10, sample_size=5000)
        
        elif cmd.startswith("relate "):
            parts = cmd[7:].strip().split()
            if len(parts) == 2:
                try:
                    id1 = int(parts[0])
                    id2 = int(parts[1])
                    extractor.analyze_token_relationship(id1, id2)
                except ValueError:
                    print("错误: token ID 必须是数字")
            else:
                print("用法: relate <id1> <id2>")
        
        elif cmd.startswith("explore "):
            try:
                token_id = int(cmd[8:].strip())
                extractor.explore_semantic_space(token_id, radius=0.3, sample_size=5000)
            except ValueError:
                print("错误: token ID 必须是数字")
        
        elif cmd.startswith("search "):
            text = cmd[7:].strip()
            results = extractor.find_token_by_text(text)
            print(f"\n找到 {len(results)} 个 token:")
            for token_id, token_text in results:
                print(f"  [{token_id}] {token_text}")
        
        elif cmd == "quit":
            break
        
        else:
            print("未知命令")
    
    extractor.close()
    print("\n再见！")

if __name__ == "__main__":
    interactive_mode()
