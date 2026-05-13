"""
图像压缩程序
实现三种压缩方法：RLE编码、霍夫曼编码、DCT变换编码
"""

import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os
import heapq
from collections import Counter
import pickle
import struct
import tempfile

class RLECompressor:
    """RLE行程编码压缩器"""
    
    def compress(self, image):
        """压缩图像"""
        if len(image.shape) == 3:
            # 彩色图像，分别处理每个通道
            compressed_channels = []
            for channel in range(image.shape[2]):
                channel_data = image[:, :, channel].flatten()
                compressed = self._rle_encode(channel_data)
                compressed_channels.append(compressed)
            return {
                'type': 'RLE',
                'shape': image.shape,
                'channels': compressed_channels
            }
        else:
            # 灰度图像
            image_data = image.flatten()
            compressed = self._rle_encode(image_data)
            return {
                'type': 'RLE',
                'shape': image.shape,
                'data': compressed
            }
    
    def _rle_encode(self, data):
        """RLE编码"""
        if len(data) == 0:
            return []
        
        encoded = []
        i = 0
        while i < len(data):
            count = 1
            value = data[i]
            # 计算连续相同值的数量
            while i + count < len(data) and data[i + count] == value and count < 255:
                count += 1
            encoded.append((count, int(value)))
            i += count
        return encoded
    
    def decompress(self, compressed_data):
        """解压缩图像"""
        shape = compressed_data['shape']
        
        if 'channels' in compressed_data:
            # 彩色图像
            channels = []
            for compressed in compressed_data['channels']:
                channel_data = self._rle_decode(compressed)
                channels.append(channel_data)
            image = np.array(channels).reshape(shape[2], shape[0], shape[1]).transpose(1, 2, 0)
        else:
            # 灰度图像
            image_data = self._rle_decode(compressed_data['data'])
            image = np.array(image_data).reshape(shape)
        
        return image.astype(np.uint8)
    
    def _rle_decode(self, encoded):
        """RLE解码"""
        decoded = []
        for count, value in encoded:
            decoded.extend([value] * count)
        return decoded
    
    def calculate_compression_ratio(self, original_size, compressed_data):
        """计算压缩比"""
        if 'channels' in compressed_data:
            compressed_size = sum(len(ch) * 2 for ch in compressed_data['channels'])  # (count, value) 每个2字节
        else:
            compressed_size = len(compressed_data['data']) * 2
        
        ratio = original_size / compressed_size if compressed_size > 0 else 0
        
        # 如果压缩比小于1，说明压缩后数据反而增大
        if ratio < 1.0:
            compressed_data['_warning'] = f"警告：RLE编码对当前图像效果不佳，压缩后数据增大{(1/ratio - 1)*100:.1f}%。建议使用霍夫曼编码或DCT编码。"
        
        return ratio
    
    def predict_compression_effectiveness(self, image):
        """预测压缩效果（基于图像复杂度）"""
        if len(image.shape) == 3:
            # 计算图像复杂度：相邻像素差异的平均值
            diff = np.abs(np.diff(image.astype(float), axis=1))
            complexity = np.mean(diff)
        else:
            diff = np.abs(np.diff(image.astype(float), axis=1))
            complexity = np.mean(diff)
        
        # 复杂度越高，RLE编码效果越差
        if complexity < 5:
            return "优秀", "图像简单，RLE编码效果预期良好"
        elif complexity < 15:
            return "良好", "图像中等复杂度，RLE编码可能有效"
        else:
            return "较差", "图像复杂，RLE编码效果可能不佳，建议使用其他方法"


class HuffmanCompressor:
    """霍夫曼编码压缩器"""
    
    def compress(self, image):
        """压缩图像"""
        if len(image.shape) == 3:
            # 彩色图像
            compressed_channels = []
            huffman_trees = []
            for channel in range(image.shape[2]):
                channel_data = image[:, :, channel].flatten()
                tree, encoded = self._huffman_encode(channel_data)
                compressed_channels.append(encoded)
                huffman_trees.append(tree)
            return {
                'type': 'Huffman',
                'shape': image.shape,
                'channels': compressed_channels,
                'trees': huffman_trees
            }
        else:
            # 灰度图像
            image_data = image.flatten()
            tree, encoded = self._huffman_encode(image_data)
            return {
                'type': 'Huffman',
                'shape': image.shape,
                'data': encoded,
                'tree': tree
            }
    
    def _huffman_encode(self, data):
        """霍夫曼编码"""
        # 统计频率
        freq = Counter(data)
        
        # 构建霍夫曼树
        heap = [[weight, [char, ""]] for char, weight in freq.items()]
        heapq.heapify(heap)
        
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            for pair in lo[1:]:
                pair[1] = '0' + pair[1]
            for pair in hi[1:]:
                pair[1] = '1' + pair[1]
            heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
        
        # 生成编码表
        huffman_tree = dict(heap[0][1:])
        
        # 编码数据
        encoded = ''.join(huffman_tree[char] for char in data)
        
        return huffman_tree, encoded
    
    def decompress(self, compressed_data):
        """解压缩图像"""
        shape = compressed_data['shape']
        
        if 'channels' in compressed_data:
            # 彩色图像
            channels = []
            for i, encoded in enumerate(compressed_data['channels']):
                tree = compressed_data['trees'][i]
                channel_data = self._huffman_decode(encoded, tree)
                channels.append(channel_data)
            image = np.array(channels).reshape(shape[2], shape[0], shape[1]).transpose(1, 2, 0)
        else:
            # 灰度图像
            image_data = self._huffman_decode(compressed_data['data'], compressed_data['tree'])
            image = np.array(image_data).reshape(shape)
        
        return image.astype(np.uint8)
    
    def _huffman_decode(self, encoded, tree):
        """霍夫曼解码"""
        reverse_tree = {v: k for k, v in tree.items()}
        decoded = []
        current_code = ""
        
        for bit in encoded:
            current_code += bit
            if current_code in reverse_tree:
                decoded.append(reverse_tree[current_code])
                current_code = ""
        
        return decoded
    
    def calculate_compression_ratio(self, original_size, compressed_data):
        """计算压缩比"""
        if 'channels' in compressed_data:
            compressed_size = sum(len(encoded) for encoded in compressed_data['channels']) / 8  # 转换为字节
            compressed_size += sum(len(tree) * 2 for tree in compressed_data['trees'])  # 树的大小
        else:
            compressed_size = len(compressed_data['data']) / 8
            compressed_size += len(compressed_data['tree']) * 2
        
        return original_size / compressed_size if compressed_size > 0 else 0


class DCTCompressor:
    """DCT变换编码压缩器（类似JPEG）"""
    
    def __init__(self, quality=50):
        """初始化，quality为质量参数（1-100）"""
        self.quality = max(1, min(100, quality))
        self.quantization_table = self._get_quantization_table()
    
    def _get_quantization_table(self):
        """获取量化表"""
        # 标准JPEG量化表
        base_table = np.array([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99]
        ])
        
        # 根据质量调整量化表
        if self.quality < 50:
            scale = 5000 / self.quality
        else:
            scale = 200 - 2 * self.quality
        
        return np.clip((base_table * scale / 100).astype(int), 1, 255)
    
    def compress(self, image):
        """压缩图像"""
        if len(image.shape) == 3:
            # 彩色图像，转换为YUV
            yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            compressed_channels = []
            for channel in range(3):
                channel_data = yuv[:, :, channel].astype(np.float32) - 128
                compressed = self._dct_compress_channel(channel_data)
                compressed_channels.append(compressed)
            return {
                'type': 'DCT',
                'shape': image.shape,
                'channels': compressed_channels,
                'quality': self.quality
            }
        else:
            # 灰度图像
            image_data = image.astype(np.float32) - 128
            compressed = self._dct_compress_channel(image_data)
            return {
                'type': 'DCT',
                'shape': image.shape,
                'data': compressed,
                'quality': self.quality
            }
    
    def _dct_compress_channel(self, channel_data):
        """对单个通道进行DCT压缩"""
        h, w = channel_data.shape
        compressed_blocks = []
        
        # 根据质量参数动态调整保留的系数数量
        # 质量越低，保留的系数越少，压缩比越高
        if self.quality >= 80:
            keep_coeffs = 48  # 高质量：保留48个系数
        elif self.quality >= 50:
            keep_coeffs = 32  # 中等质量：保留32个系数
        elif self.quality >= 30:
            keep_coeffs = 20  # 较低质量：保留20个系数
        elif self.quality >= 15:
            keep_coeffs = 12  # 低质量：保留12个系数
        else:
            keep_coeffs = 8   # 极低质量：保留8个系数
        
        # 8x8块处理
        for i in range(0, h, 8):
            for j in range(0, w, 8):
                block = channel_data[i:i+8, j:j+8]
                # 填充到8x8
                if block.shape[0] < 8 or block.shape[1] < 8:
                    padded = np.zeros((8, 8))
                    padded[:block.shape[0], :block.shape[1]] = block
                    block = padded
                
                # DCT变换
                dct_block = cv2.dct(block)
                
                # 量化
                quantized = np.round(dct_block / self.quantization_table).astype(int)
                
                # 只保留低频系数（Zigzag扫描的前N个）
                zigzag = self._zigzag_scan(quantized)
                # 根据质量参数动态调整保留的系数数量
                keep_coeffs_actual = min(keep_coeffs, len(zigzag))
                compressed_blocks.append(zigzag[:keep_coeffs_actual])
        
        return compressed_blocks
    
    def _zigzag_scan(self, block):
        """Zigzag扫描"""
        result = []
        for i in range(8):
            for j in range(i + 1):
                if i % 2 == 0:
                    result.append(block[i - j, j])
                else:
                    result.append(block[j, i - j])
        return result
    
    def decompress(self, compressed_data):
        """解压缩图像"""
        shape = compressed_data['shape']
        quality = compressed_data.get('quality', 50)
        
        # 重新计算量化表
        self.quality = quality
        self.quantization_table = self._get_quantization_table()
        
        if 'channels' in compressed_data:
            # 彩色图像
            channels = []
            for compressed in compressed_data['channels']:
                channel_data = self._dct_decompress_channel(compressed, shape[:2])
                channels.append(channel_data)
            
            # 重构YUV图像
            yuv = np.stack(channels, axis=2)
            image = cv2.cvtColor(yuv.astype(np.uint8), cv2.COLOR_YUV2RGB)
        else:
            # 灰度图像
            image_data = self._dct_decompress_channel(compressed_data['data'], shape)
            image = image_data.astype(np.uint8)
        
        return image
    
    def _dct_decompress_channel(self, compressed_blocks, shape):
        """解压缩单个通道"""
        h, w = shape[:2]
        reconstructed = np.zeros((h, w), dtype=np.float32)
        
        block_idx = 0
        for i in range(0, h, 8):
            for j in range(0, w, 8):
                # 重构8x8块
                zigzag = compressed_blocks[block_idx]
                block = self._inverse_zigzag(zigzag)
                
                # 反量化
                dequantized = block * self.quantization_table
                
                # 逆DCT
                idct_block = cv2.idct(dequantized)
                
                # 放置到图像中
                end_i = min(i + 8, h)
                end_j = min(j + 8, w)
                reconstructed[i:end_i, j:end_j] = idct_block[:end_i-i, :end_j-j] + 128
                
                block_idx += 1
        
        return np.clip(reconstructed, 0, 255)
    
    def _inverse_zigzag(self, zigzag):
        """逆Zigzag扫描"""
        block = np.zeros((8, 8), dtype=np.float32)
        idx = 0
        for i in range(8):
            for j in range(i + 1):
                if idx < len(zigzag):
                    if i % 2 == 0:
                        block[i - j, j] = zigzag[idx]
                    else:
                        block[j, i - j] = zigzag[idx]
                    idx += 1
        return block
    
    def calculate_compression_ratio(self, original_size, compressed_data):
        """计算压缩比"""
        if 'channels' in compressed_data:
            compressed_size = sum(len(block) for ch in compressed_data['channels'] for block in ch) * 4  # 每个系数4字节
        else:
            compressed_size = sum(len(block) for block in compressed_data['data']) * 4
        
        ratio = original_size / compressed_size if compressed_size > 0 else 0
        
        # 如果压缩比小于1，说明压缩后数据反而增大
        if ratio < 1.0:
            quality = compressed_data.get('quality', 50)
            compressed_data['_warning'] = f"警告：DCT编码（质量{quality}）对当前图像压缩效果不佳，压缩后数据增大{(1/ratio - 1)*100:.1f}%。建议降低质量参数（<{quality}）以获得更高压缩比。"
        
        return ratio


class ImageCompressionApp:
    """图像压缩应用程序GUI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("图像压缩程序")
        self.root.geometry("1200x800")
        
        self.original_image = None
        self.compressed_image = None
        self.compressed_data = None
        self.current_method = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """设置用户界面"""
        # 顶部控制面板
        control_frame = tk.Frame(self.root, bg='#f0f0f0', pady=10)
        control_frame.pack(fill=tk.X)
        
        # 文件选择
        file_frame = tk.Frame(control_frame)
        file_frame.pack(side=tk.LEFT, padx=10)
        
        tk.Button(file_frame, text="选择图像", command=self.load_image, 
                 bg='#4CAF50', fg='white', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        
        # 压缩方法选择
        method_frame = tk.Frame(control_frame)
        method_frame.pack(side=tk.LEFT, padx=10)
        
        tk.Label(method_frame, text="压缩方法:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.method_var = tk.StringVar(value="RLE")
        methods = [("RLE编码", "RLE"), ("霍夫曼编码", "Huffman"), ("DCT变换", "DCT")]
        for text, value in methods:
            tk.Radiobutton(method_frame, text=text, variable=self.method_var, 
                          value=value, font=('Arial', 9)).pack(side=tk.LEFT, padx=5)
        
        # DCT质量参数
        self.quality_frame = tk.Frame(control_frame)
        self.quality_frame.pack(side=tk.LEFT, padx=10)
        tk.Label(self.quality_frame, text="DCT质量:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.quality_var = tk.IntVar(value=50)
        self.quality_scale = tk.Scale(self.quality_frame, from_=1, to=100, 
                                      orient=tk.HORIZONTAL, variable=self.quality_var,
                                      length=150, font=('Arial', 9))
        self.quality_scale.pack(side=tk.LEFT)
        
        # 压缩按钮
        tk.Button(control_frame, text="压缩", command=self.compress_image,
                 bg='#2196F3', fg='white', font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)
        
        # 保存按钮
        tk.Button(control_frame, text="保存压缩结果", command=self.save_compressed,
                 bg='#FF9800', fg='white', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        
        # 主显示区域
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 原图显示
        original_frame = tk.LabelFrame(main_frame, text="原始图像", font=('Arial', 11, 'bold'))
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.original_label = tk.Label(original_frame, text="请选择图像文件", 
                                      bg='white', font=('Arial', 12))
        self.original_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 压缩后图像显示
        compressed_frame = tk.LabelFrame(main_frame, text="压缩后图像", font=('Arial', 11, 'bold'))
        compressed_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.compressed_label = tk.Label(compressed_frame, text="压缩后图像将显示在这里", 
                                        bg='white', font=('Arial', 12))
        self.compressed_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 信息显示区域
        info_frame = tk.LabelFrame(self.root, text="压缩信息", font=('Arial', 11, 'bold'))
        info_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.info_text = tk.Text(info_frame, height=6, font=('Arial', 10))
        self.info_text.pack(fill=tk.X, padx=5, pady=5)
    
    def format_file_size(self, size_bytes):
        """格式化文件大小，返回KB或MB格式的字符串"""
        if size_bytes < 1024:
            return f"{size_bytes:.2f} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.2f} KB"
        else:
            return f"{size_bytes / (1024 * 1024):.2f} MB"
    
    def load_image(self):
        """加载图像"""
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("JPEG文件", "*.jpg *.jpeg"),
                ("PNG文件", "*.png"),
                ("BMP文件", "*.bmp"),
                ("TIFF文件", "*.tiff *.tif"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                # 获取原始文件大小
                original_file_size = os.path.getsize(file_path)
                
                # 使用PIL读取图像（支持更多格式）
                pil_image = Image.open(file_path)
                # 转换为RGB（如果是RGBA或其他格式）
                if pil_image.mode != 'RGB':
                    if pil_image.mode == 'RGBA':
                        # 创建白色背景
                        background = Image.new('RGB', pil_image.size, (255, 255, 255))
                        background.paste(pil_image, mask=pil_image.split()[3])
                        pil_image = background
                    else:
                        pil_image = pil_image.convert('RGB')
                
                # 转换为numpy数组
                self.original_image = np.array(pil_image)
                self.image_format = os.path.splitext(file_path)[1].lower()
                self.original_file_path = file_path
                self.original_file_size = original_file_size
                
                # 显示图像
                self.display_image(self.original_image, self.original_label)
                
                self.info_text.delete(1.0, tk.END)
                self.info_text.insert(tk.END, f"已加载图像: {os.path.basename(file_path)}\n")
                self.info_text.insert(tk.END, f"图像尺寸: {self.original_image.shape[1]}x{self.original_image.shape[0]}\n")
                self.info_text.insert(tk.END, f"图像格式: {self.image_format}\n")
                self.info_text.insert(tk.END, f"存储大小: {self.format_file_size(original_file_size)}\n")
                
            except Exception as e:
                messagebox.showerror("错误", f"无法加载图像: {str(e)}")
    
    def display_image(self, image, label):
        """显示图像"""
        # 调整图像大小以适应显示区域
        label.update_idletasks()
        max_width = label.winfo_width() - 20
        max_height = label.winfo_height() - 20
        
        if max_width <= 1 or max_height <= 1:
            max_width = 400
            max_height = 300
        
        h, w = image.shape[:2]
        scale = min(max_width / w, max_height / h, 1.0)
        
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 调整大小
        pil_image = Image.fromarray(image)
        pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # 转换为PhotoImage
        photo = ImageTk.PhotoImage(pil_image)
        label.config(image=photo, text="")
        label.image = photo  # 保持引用
    
    def compress_image(self):
        """压缩图像"""
        if self.original_image is None:
            messagebox.showwarning("警告", "请先选择图像文件")
            return
        
        method = self.method_var.get()
        self.current_method = method
        
        try:
            # 创建压缩器
            if method == "RLE":
                compressor = RLECompressor()
            elif method == "Huffman":
                compressor = HuffmanCompressor()
            elif method == "DCT":
                quality = self.quality_var.get()
                compressor = DCTCompressor(quality=quality)
            else:
                messagebox.showerror("错误", "未知的压缩方法")
                return
            
            # 压缩效果预测（仅对RLE编码）
            if method == "RLE":
                prediction, suggestion = compressor.predict_compression_effectiveness(self.original_image)
                self.info_text.insert(tk.END, f"\n压缩效果预测: {prediction}\n")
                self.info_text.insert(tk.END, f"建议: {suggestion}\n")
            
            # 压缩
            self.info_text.insert(tk.END, f"\n开始压缩...\n方法: {method}\n")
            if method == "DCT":
                quality = self.quality_var.get()
                self.info_text.insert(tk.END, f"DCT质量参数: {quality}\n")
            self.root.update()
            
            self.compressed_data = compressor.compress(self.original_image)
            self.compressed_image = compressor.decompress(self.compressed_data)
            
            # 计算压缩比
            original_size = self.original_image.nbytes
            compression_ratio = compressor.calculate_compression_ratio(original_size, self.compressed_data)
            
            # 计算PSNR（峰值信噪比）
            if method == "DCT":
                mse = np.mean((self.original_image.astype(float) - self.compressed_image.astype(float)) ** 2)
                if mse == 0:
                    psnr = float('inf')
                else:
                    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
            else:
                # 无损压缩，PSNR为无穷大
                psnr = float('inf')
            
            # 显示压缩后图像
            self.display_image(self.compressed_image, self.compressed_label)
            
            # 计算压缩后图像的实际存储大小（保存为临时文件）
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=self.image_format)
            temp_file_path = temp_file.name
            temp_file.close()
            
            try:
                # 保存压缩后的图像到临时文件
                pil_compressed = Image.fromarray(self.compressed_image)
                pil_compressed.save(temp_file_path, quality=95 if method == "DCT" else None)
                compressed_file_size = os.path.getsize(temp_file_path)
                
                # 删除临时文件
                os.remove(temp_file_path)
            except Exception:
                # 如果保存失败，使用numpy数组大小作为估算
                compressed_file_size = self.compressed_image.nbytes
            
            # 显示信息
            self.info_text.insert(tk.END, f"\n压缩完成！\n")
            self.info_text.insert(tk.END, f"\n【原始图像】\n")
            self.info_text.insert(tk.END, f"图像尺寸: {self.original_image.shape[1]}x{self.original_image.shape[0]}\n")
            self.info_text.insert(tk.END, f"图像格式: {self.image_format}\n")
            self.info_text.insert(tk.END, f"存储大小: {self.format_file_size(self.original_file_size)}\n")
            self.info_text.insert(tk.END, f"内存大小: {self.format_file_size(original_size)}\n")
            
            self.info_text.insert(tk.END, f"\n【压缩后图像】\n")
            self.info_text.insert(tk.END, f"图像尺寸: {self.compressed_image.shape[1]}x{self.compressed_image.shape[0]}\n")
            self.info_text.insert(tk.END, f"图像格式: {self.image_format}\n")
            self.info_text.insert(tk.END, f"存储大小: {self.format_file_size(compressed_file_size)}\n")
            self.info_text.insert(tk.END, f"内存大小: {self.format_file_size(self.compressed_image.nbytes)}\n")
            
            self.info_text.insert(tk.END, f"\n【压缩统计】\n")
            if method == "DCT":
                compressed_size = original_size / compression_ratio
                self.info_text.insert(tk.END, f"压缩比: {compression_ratio:.2f}:1\n")
                self.info_text.insert(tk.END, f"PSNR: {psnr:.2f} dB\n")
                if compression_ratio < 1.0:
                    self.info_text.insert(tk.END, f"⚠️ 压缩后数据增大 {(1/compression_ratio - 1)*100:.1f}%\n")
            else:
                compressed_size = original_size / compression_ratio
                self.info_text.insert(tk.END, f"压缩比: {compression_ratio:.2f}:1\n")
                self.info_text.insert(tk.END, f"PSNR: 无损压缩 (∞ dB)\n")
                if compression_ratio < 1.0:
                    self.info_text.insert(tk.END, f"⚠️ 压缩后数据增大 {(1/compression_ratio - 1)*100:.1f}%\n")
            
            # 显示警告信息（如果有）
            if '_warning' in self.compressed_data:
                self.info_text.insert(tk.END, f"\n⚠️ {self.compressed_data['_warning']}\n")
                # 使用不同颜色显示警告
                self.info_text.tag_add("warning", "end-2l", "end-1l")
                self.info_text.tag_config("warning", foreground="red")
            
        except Exception as e:
            messagebox.showerror("错误", f"压缩失败: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def save_compressed(self):
        """保存压缩结果"""
        if self.compressed_image is None:
            messagebox.showwarning("警告", "请先压缩图像")
            return
        
        # 选择保存位置
        file_path = filedialog.asksaveasfilename(
            title="保存压缩后的图像",
            defaultextension=self.image_format,
            filetypes=[
                ("JPEG文件", "*.jpg"),
                ("PNG文件", "*.png"),
                ("BMP文件", "*.bmp"),
                ("TIFF文件", "*.tiff"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                # 保存图像
                pil_image = Image.fromarray(self.compressed_image)
                pil_image.save(file_path)
                
                messagebox.showinfo("成功", f"图像已保存到:\n{file_path}")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")


def main():
    root = tk.Tk()
    app = ImageCompressionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

