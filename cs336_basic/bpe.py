import regex as re
import os
import multiprocessing as mp
from collections import defaultdict
import psutil

# 用于预标记化的简化 GPT-2 样式正则表达式模式(使用标准 re 模块)
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(f, num_processes, special_token_bytes):
    """
    查找文件中与特殊标记对齐的块边界。

    Args:
        f:打开文件句柄
        num_processes:进程/块的数量
        Special_token_bytes:特殊标记作为字节来对齐边界

    return:
        块边界的字节位置列表
    """
    # 获取文件大小
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)

    # 计算大致的块大小
    chunk_size = file_size // num_processes

    boundaries = [0]

    # 查找与特殊标记对齐的边界
    for i in range(1, num_processes):
        # 从近似边界开始
        target_pos = i * chunk_size
        f.seek(target_pos)

        # 预读以查找下一个出现的特殊标记
        search_window = min(chunk_size, file_size - target_pos)
        data = f.read(search_window)

        # 查找数据中的特殊标记
        idx = data.find(special_token_bytes)

        if idx != -1:
            # 在特殊标记后对齐边界
            boundary_pos = target_pos + idx + len(special_token_bytes)
        else:
            # 如果没有找到特殊标记，则使用大致位置
            boundary_pos = target_pos
        boundaries.append(boundary_pos)
    
    # 添加最终边界
    boundaries.append(file_size)

    return boundaries

def process_chunk(args):
    """处理文件的一大块并返回字数。"""
    start, end, input_path, special_tokens = args
    word_counts = defaultdict(int)

    with open(input_path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end - start).decode('utf-8', errors='ignore')

        # 根据特殊token拆分,防止跨边界
        if special_tokens:
            pattern = '|'.join(re.escape(token) for token in special_tokens)
            text_segments = re.split(f'({pattern})', chunk)
        else:
            text_segments = [chunk]
        
        for segment in text_segments:
            if segment in special_tokens:
                continue  # 计数时跳过特殊标记

            # 应用 GPT-2 正则表达式模式
            for match in re.finditer(GPT2_SPLIT_PATTERN, segment):
                token_text = match.group()
                token_bytes = tuple(token_text.encode('utf-8'))
                word_counts[token_bytes] += 1
        return word_counts

def train_bpe_tokenizer(input_path: str, vocab_size: int, special_tokens: list[str], verbose: bool = True, use_multiprocessing: bool = True) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    从文本文件训练字节级字节对编码 (BPE) 分词器。
    
    参数:
        input_path:包含 BPE 分词器训练数据的输入文本文件的路径
        vocab_size:最终词汇表的最大大小(包括初始字节+特殊标记+合并)
        Special_tokens:要包含在词汇表中的特殊标记字符串列表
        verbose:是否打印训练进度信息
        
    返回:
        vocab:完整的分词器词汇表，将标记 ID 映射到字节序列
        merges:训练期间执行的 BPE 合并操作的有序列表
    """
    import time

    # 初始化分析
    process = psutil.Process()
    training_start_time = time.time()
    initial_memory = process.memory_info().rss / (1024 * 1024)  # 单位: MB
    peak_memory = initial_memory
    
    def update_memory_stats():
        nonlocal peak_memory
        current_memory = process.memory_info().rss / (1024 * 1024)  # 单位: MB
        peak_memory = max(peak_memory, current_memory)
        return current_memory

    if verbose:
        print(f"=== BPE TRAINING PROFILER STARTED ===")
        print(f"Input file: {input_path}")
        print(f"Target vocab size: {vocab_size:,}")
        print(f"Initial memory usage: {initial_memory:.2f} MB")
        if os.path.exists(input_path):
            file_size = os.path.getsize(input_path)
            print(f"Input file size: {file_size / (1024**3):.2f} GB ({file_size:,} bytes)")
        print(f"Starting time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
    
    # 使用字节 0 -255 初始化词汇表
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256

    # 向词汇表中添加特殊token
    for token in special_tokens:
        token_bytes = token.encode('utf-8')
        vocab[next_id] = token_bytes
        next_id += 1
    
    if verbose:
        if use_multiprocessing:
            print("Step 1: Setting up parallel processing...")
        else:
            print("Step 1: Processing file (single-threaded)...")
    
    # 获取多处理的块边界
    if use_multiprocessing:
        num_processes = mp.cpu_count()
        if verbose:
            print(f"Using {num_processes} processes for parallel tokenization")
    else:
        num_processes = 1
        if verbose:
            print("Using single process (multiprocessing disabled for small file)")
    
    with open(input_path, 'rb') as f:
        if special_tokens:
            # 使用第一个特殊标记作为分块边界
            if verbose:
                print(f"Finding chunk boundaries aligned with special token: {special_tokens[0]}")
            boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode('utf-8'))
        else:
            # 使用简单的分块，无需特殊的标记对齐
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            chunk_size = file_size // num_processes
            boundaries = [i * chunk_size for i in range(num_processes + 1)]
            boundaries[-1] = file_size
            if verbose:
                print(f"File size: {file_size:,} bytes, chunk size: {chunk_size:,} bytes")
    
    if verbose:
        print(f"Created {len(boundaries)-1} chunks for processing")
        print("\nStep 2: Pre-tokenizing text corpus...")
        print(f"Starting parallel processing at {time.strftime('%H:%M:%S')}")
    
    # 并行处理块
    chunk_args = []
    total_bytes_to_process = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunk_args.append((start, end, input_path, special_tokens))
        total_bytes_to_process += (end - start)
    
    if verbose:
        print(f"Total data to process: {total_bytes_to_process / (1024**2):.2f} MB across {len(chunk_args)} chunks")
        print(f"Average chunk size: {total_bytes_to_process / len(chunk_args) / (1024**2):.2f} MB")
    
    start_time = time.time()
    if use_multiprocessing and num_processes > 1:
        with mp.Pool(processes=num_processes) as pool:
            chunk_results = pool.map(process_chunk, chunk_args)
    else:
        # 单线程处理
        chunk_results = [process_chunk(args) for args in chunk_args]
    tokenization_time = time.time() - start_time
    current_memory = update_memory_stats()

    if verbose:
        throughput_mb_per_sec = (total_bytes_to_process / (1024**2)) / tokenization_time
        print(f"Pre-tokenization completed in {tokenization_time:.2f} seconds")
        print(f"Throughput: {throughput_mb_per_sec:.2f} MB/s")
        print(f"Memory after tokenization: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
    
    # 合并所有块的结果
    if verbose:
        print(f"Merging results from {len(chunk_results)} chunks...")

    merge_start_time = time.time()
    word_counts = defaultdict(int)
    total_tokens = 0
    for i, chunk_result in enumerate(chunk_results):
        if verbose and len(chunk_results) > 4 and (i + 1) % max(1, len(chunk_results) // 4) == 0:
            print(f"  Processed {i + 1}/{len(chunk_results)} chunks...")
        for word, count in chunk_result.items():
            word_counts[word] += count
            total_tokens += count
    
    merge_time = time.time() - merge_start_time
    current_memory = update_memory_stats()
    if verbose:
        print(f"Chunk merging completed in {merge_time:.2f} seconds")
        print(f"Found {len(word_counts):,} unique word types")
        print(f"Total token count: {total_tokens:,}")
        print(f"Memory after word counting: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
        print(f"Most common words:")
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        for i, (word_bytes, count) in enumerate(sorted_words[:5]):
            try:
                word_str = bytes(word_bytes).decode('utf-8', errors='replace')
                print(f"  {i+1}. '{word_str}' -> {count:,} times")
            except:
                print(f"  {i+1}. {word_bytes} -> {count:,} times")

    # 转换为 BPE 工作模式(字节值列表)
    word_freq = {}
    for word_bytes, freq in word_counts.items():
        word_tokens = list(word_bytes)
        word_freq[tuple(word_tokens)] = freq

    merges = []
    pair_index = {} # 用于配对计数的高效索引

    """
        在 BPE 训练里做“高效统计相邻 token 对(bigram)出现次数”的。
        update_pair_index(word_freq, pair_index) 做什么
            输入 word_freq: {word(tuple[int]): freq(int)}, 
                word 是一个“词”的 token 序列(如 (12, 98, 5, ...)), freq 是这个词在语料里出现次数。
            输出/更新 pair_index: 把每个相邻对 pair=(word[i], word[i+1]) 建一个倒排表，记录它在什么 word、什么位置 i 出现，以及该 word 的 freq。
            结构大概是: pair_index[pair] = [(word, i, freq), (word2, j, freq2), ...]
        
        为什么要存 freq
            因为一个 word 出现 freq 次，那么这个 word 里的每个相邻对也就贡献 freq 次(按 BPE 计数方式)。
        
        count_pairs(pair_index) 做什么
            遍历每个 pair 的倒排表 occurrences
            把里面的 freq 求和:total_count = sum(freq for _, _, freq in occurrences)
            得到 pair_counts[pair] = total_count,也就是该相邻对在整个语料中的总出现次数(加权后)。
        
        一个小例子
            word_freq = {(1,2,3): 4, (2,3): 10}
            (1,2) 出现总数 = 4
            (2,3) 出现总数 = 4 + 10 = 14
        
        注意点
            现在的实现把 (word, i, freq) 都存下来，会占内存；但换来的是后面统计/更新能更快(尤其当你在 BPE 循环里反复更新计数时)。
    """
    def update_pair_index(word_freq, pair_index):
        """更新对索引以实现高效计数。"""
        pair_index.clear()
        for word, freq in word_freq.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                if pair not in pair_index:
                    pair_index[pair] = []
                pair_index[pair].append((word, i, freq))
    
    def count_pairs(pair_index):
        """使用索引有效地计算对频率。"""
        pair_counts = defaultdict(int)
        for pair, occurrences in pair_index.items():
            total_count = sum(freq for _, _, freq in occurrences)
            pair_counts[pair] = total_count
        return pair_counts
    
    # BPE 训练循环
    target_merges = vocab_size - len(vocab)

    current_memory = update_memory_stats()
    if verbose:
        print(f"\nStep 3: Training BPE with {target_merges:,} merges...")
        print(f"Initial vocabulary size: {len(vocab)} (256 bytes + {len(special_tokens)} special tokens)")
        print(f"Memory before BPE training: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
        print("=" * 60)

    bpe_start_time = time.time()

    for merge_num in range(target_merges):
        merge_step_start = time.time()
        
        # 更新对索引
        update_pair_index(word_freq, pair_index)
        
        # 高效计数对
        pair_counts = count_pairs(pair_index)
        
        if not pair_counts:
            if verbose:
                print(f"No more pairs to merge at step {merge_num + 1}")
            break
            
        # 找到最频繁的对（具有确定性的平局决胜）
        # 当频率相同时，使用 (left_bytes, right_bytes) 的字典顺序比较
        best_pair = max(pair_counts.items(), key=lambda x: (x[1], vocab[x[0][0]], vocab[x[0][1]]))[0]
        best_count = pair_counts[best_pair]
        
        # 创建新的合并令牌
        new_token_id = next_id
        next_id += 1
        
        # 获取正在合并的标记的字节序列
        left_bytes = vocab[best_pair[0]]
        right_bytes = vocab[best_pair[1]]
        
        # 将合并记录为字节序列
        merges.append((left_bytes, right_bytes))
        
        # 更新词汇表——合并两个字节序列
        vocab[new_token_id] = left_bytes + right_bytes
        
        # 通过应用合并更新词频
        new_word_freq = {}
        
        for word, freq in word_freq.items():
            new_word = []
            i = 0
            while i < len(word):
                if (i < len(word) - 1 and 
                    word[i] == best_pair[0] and 
                    word[i + 1] == best_pair[1]):
                    new_word.append(new_token_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            
            new_word_tuple = tuple(new_word)
            if new_word_tuple in new_word_freq:
                new_word_freq[new_word_tuple] += freq
            else:
                new_word_freq[new_word_tuple] = freq
        
        word_freq = new_word_freq
        merge_step_time = time.time() - merge_step_start
        
        # 定期更新内存统计信息
        if (merge_num + 1) % 100 == 0:
            update_memory_stats()
        
        # 进度记录
        if verbose:
            if (merge_num + 1) % 100 == 0 or merge_num < 10 or (merge_num + 1) % 1000 == 0:
                current_memory = update_memory_stats()
                try:
                    left_str = left_bytes.decode('utf-8', errors='replace')
                    right_str = right_bytes.decode('utf-8', errors='replace')
                    merged_str = (left_bytes + right_bytes).decode('utf-8', errors='replace')
                    print(f"Merge {merge_num + 1:4d}/{target_merges}: "
                          f"'{left_str}' + '{right_str}' -> '{merged_str}' "
                          f"(freq: {best_count:,}, time: {merge_step_time:.3f}s, mem: {current_memory:.1f}MB)")
                except:
                    print(f"Merge {merge_num + 1:4d}/{target_merges}: "
                          f"{left_bytes} + {right_bytes} -> {left_bytes + right_bytes} "
                          f"(freq: {best_count:,}, time: {merge_step_time:.3f}s, mem: {current_memory:.1f}MB)")
    
    bpe_time = time.time() - bpe_start_time
    total_training_time = time.time() - training_start_time
    final_memory = update_memory_stats()
    
    if verbose:
        print("=" * 60)
        print(f"BPE training completed in {bpe_time:.2f} seconds")
        print(f"Final vocabulary size: {len(vocab)}")
        print(f"Total merges performed: {len(merges)}")
        
        # 显示压缩统计信息
        if word_counts:
            original_tokens = sum(len(bytes(word_bytes)) for word_bytes, count in word_counts.items() for _ in range(count))
            compressed_tokens = sum(len(word) for word, count in word_freq.items() for _ in range(count))
            compression_ratio = original_tokens / compressed_tokens if compressed_tokens > 0 else 1.0
            print(f"Compression ratio: {compression_ratio:.2f}x (from {original_tokens:,} to {compressed_tokens:,} tokens)")
        
        print("=" * 60)
        print("=== PROFILING RESULTS ===")
        print(f"TOTAL TRAINING TIME: {total_training_time / 3600:.4f} hours ({total_training_time:.2f} seconds)")
        print(f"BPE phase time: {bpe_time / 3600:.4f} hours ({bpe_time:.2f} seconds)")
        print(f"Tokenization time: {tokenization_time / 3600:.4f} hours ({tokenization_time:.2f} seconds)")
        print(f"PEAK MEMORY USAGE: {peak_memory / 1024:.3f} GB ({peak_memory:.2f} MB)")
        print(f"Final memory usage: {final_memory / 1024:.3f} GB ({final_memory:.2f} MB)")
        print(f"Memory increase: {(peak_memory - initial_memory):.2f} MB")
        print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
    
    return vocab, merges

def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], 
                  vocab_path: str, merges_path: str):
    """保存词汇并合并到磁盘文件。"""
    import pickle
    
    # 保存词汇
    with open(vocab_path, 'wb') as f:
        pickle.dump(vocab, f)
    
    # 保存合并
    with open(merges_path, 'wb') as f:
        pickle.dump(merges, f)


def load_tokenizer(vocab_path: str, merges_path: str) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """从磁盘文件加载词汇并合并。"""
    import pickle
    
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    
    with open(merges_path, 'rb') as f:
        merges = pickle.load(f)
    
    return vocab, merges
