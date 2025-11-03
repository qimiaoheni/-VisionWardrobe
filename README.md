# 多模态服饰检索系统 (VisionWardrobe)

一个基于深度学习的多模态服饰检索系统，支持文本、图片和混合检索模式，提供直观的Web界面进行时尚商品搜索。

## 项目特性

### 多模态检索

- **文本检索**：通过自然语言描述搜索时尚商品
- **图片检索**：上传商品图片进行相似商品搜索
- **混合检索**：结合文本和图片进行更精确的检索
- **权重调节**：可调节文本和图片的权重比例

### 现代化界面

- **响应式设计**：适配各种屏幕尺寸
- **聊天式历史**：查询历史像聊天界面一样保留
- **图片预览**：支持全屏图片预览功能
- **半透明效果**：毛玻璃背景，现代UI设计

### 智能筛选

- **性别筛选**：男装/女装/不限
- **商品类型**：Denim、Shorts、Pants等
- **结果数量**：可调节返回结果数量
- **相似度显示**：显示每个结果的相似度百分比

## 系统架构

### 前端交互层 (front/)

- **Vue 3** - 渐进式JavaScript框架
- **Element Plus** - Vue 3组件库
- **Axios** - HTTP客户端
- **Vite** - 构建工具

**功能**：提供用户界面和交互逻辑，实现搜索、筛选、结果展示等功能

### API网关层 (api/)

- **FastAPI** - 高性能Web框架
- **异步处理** - 提高并发性能
- **CORS支持** - 跨域请求处理
- **自动文档** - Swagger UI和ReDoc

**功能**：处理前端请求，路由分发，业务逻辑协调，提供RESTful API接口

### 模型服务层 (blip_finetune/)

- **BLIP模型** - 多模态预训练模型
- **LoRA微调** - 低秩适配技术
- **领域适配** - 服饰领域专用优化

**功能**：多模态特征提取，图像-文本联合理解，支持文本到图像和图像到文本的跨模态检索

### 数据处理层 (data_embedding/)

- **向量化引擎** - 图片和文本特征提取
- **批量处理** - 高效处理大规模数据
- **相似度计算** - 余弦相似度度量

**功能**：数据预处理和向量化，将商品图片和文本描述转换为256维特征向量

### 数据存储层 (vector_db/)

- **Milvus** - 高性能向量数据库
- **向量索引** - IVF、HNSW等索引优化
- **实时检索** - 毫秒级相似度搜索

**功能**：向量检索和存储，管理特征向量数据库，支持高效相似度搜索

## 项目结构

```
VisionWardrobe/
├── api/                    # API网关层 - 后端API服务
│   ├── main.py            # FastAPI应用入口
│   ├── start_server.py    # 服务器启动脚本
│   ├── test_client.py     # API测试客户端
│   ├── models/            # 数据模型
│   ├── services/          # 业务逻辑
│   └── utils/             # 工具函数
├── front/                 # 前端交互层 - Vue应用
│   ├── src/
│   │   ├── components/    # Vue组件
│   │   │   ├── ControlPanel.vue    # 控制面板
│   │   │   ├── ProductCard.vue     # 商品卡片
│   │   │   └── ResultGallery.vue   # 结果展示
│   │   ├── assets/        # 静态资源
│   │   └── App.vue        # 主应用组件
│   └── package.json       # 前端依赖
├── blip_finetune/         # 模型服务层 - BLIP模型微调
│   ├── finetune.py        # 标准微调脚本
│   ├── finetune_lora.py   # LoRA微调脚本
│   ├── finetune_lora_all_data.py  # 全数据LoRA微调
│   └── lora_layer.py      # LoRA层实现
├── data_embedding/        # 数据处理层 - 数据向量化
│   ├── model_vectorization.py     # 向量化模型类
│   ├── create_schema.ipynb        # 数据库schema创建
│   └── dataset_embedding.ipynb    # 数据集嵌入分析
├── vector_db/             # 数据存储层 - 向量数据库
│   ├── create_schema.ipynb    # 表结构创建
│   ├── insert_data.py     # 数据插入脚本
│   ├── retrieval_util.py  # 检索工具函数
│   └── test_code/         # 测试代码
├── requirements.txt       # Python依赖
└── README.md              # 项目说明
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/qimiaoheni/VisionWardrobe.git
cd VisionWardrobe
```

### 2. 安装后端依赖

```
pip install -r requirements.txt
```

### 3. 安装前端依赖

```bash
cd front
npm install
```

### 4. 配置项目路径

修改相关文件中的项目根路径：

```python
# /api/main.py，data_embedding/model_vectorization.py
sys.path.append('/your/project/path/multimodel_fasion_retrieval')
```

### 5. 下载BLIP模型

```bash
pip install modelscope
modelscope download --model cubeai/blip-image-captioning-base --local_dir ./dir
```

### 6. 下载数据集

```python
import kagglehub
path = kagglehub.dataset_download("silverstone1903/deep-fashion-multimodal")
print("Path to dataset files:", path)
```

### 7. 配置参数

在 `api/main.py`中修改配置：

```python
MILVUS_URI = "https://your-milvus-uri"
MILVUS_TOKEN = "your-token"
MODEL_PATH = "/path/to/best_model.pth"
PROCESSOR_PATH = "/path/to/blip-processor/"
COLLECTION_NAME = "fasion_multimodel_embedding"
UPLOAD_DIR = "uploads"
IMAGES_DIR = "../../dataset/DeepFashion-MultiModal/selected_images"
```

### 8. 启动后端服务

```bash
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 9. 启动前端服务

```bash
cd front
npm run dev
```

### 10. 访问应用

打开浏览器访问 `http://localhost:5173`

## 使用说明

### 文本检索

1. 在搜索框中输入商品描述
2. 选择性别和商品类型筛选条件
3. 调节文本权重滑块
4. 点击"搜索"按钮

### 图片检索

1. 点击"选择图片"按钮上传商品图片
2. 设置筛选条件后点击"搜索"
3. 点击缩略图可全屏预览

### 混合检索

1. 同时输入文本描述和上传图片
2. 调节文本/图片权重滑块
3. 系统自动判断检索模式
4. 点击"搜索"进行混合检索

## 🔧 API接口

### 健康检查

```
GET /api/health
```

### 文本检索

```
POST /api/search/text
```

参数：`query`, `top_k`, `gender`, `product_type`

### 图片检索

```
POST /api/search/image
```

参数：`file`, `top_k`, `gender`, `product_type`

### 混合检索

```
POST /api/search/hybrid
```

参数：`text_query`, `file`, `alpha`, `top_k`, `gender`, `product_type`

## 核心功能

### 多模态检索算法

- 使用BLIP模型进行图像-文本联合理解
- 支持文本到图像和图像到文本的检索
- 混合检索通过加权融合两种模态的特征

### 向量数据库

- 使用Milvus进行高效的向量检索
- 支持多种索引类型（IVF、HNSW等）
- 实时更新和增量索引

### 智能权重调节

- 文本权重：0.0-1.0可调节
- 图片权重：自动计算为1-文本权重
- 实时预览权重比例

## 性能优化

### 检索性能

- 向量索引优化
- 批量处理机制
- 多级缓存策略

### 前端优化

- 虚拟滚动技术
- 图片懒加载
- 组件按需加载

## 致谢

- BLIP- 多模态预训练模型
- Milvus- 向量检索库
- FastAPI- 现代Web框架
- Vue.js- 渐进式JavaScript框架
- Element Plus- Vue 3组件库
