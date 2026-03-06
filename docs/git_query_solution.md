# 多仓库代码 RAG 方案设计

---

## 一、整体架构

```
多个代码仓库（GitHub / GitLab）
        ↓ Webhook 触发 / 定时同步
   ┌─────────────────────────┐
   │       索引管道           │
   │  AST解析 → 分块 → Embed  │
   └─────────────────────────┘
        ↓
   ┌─────────────────────────┐
   │    Qdrant 向量数据库      │
   │  （向量 + 元数据 + BM25） │
   └─────────────────────────┘
        ↓
   ┌─────────────────────────┐
   │       检索层             │
   │  查询改写 → 混合检索 →    │
   │  上下文扩展 → Reranker   │
   └─────────────────────────┘
        ↓
      AI Agent / 用户问答
```

---

## 二、索引管道

### 2.1 触发机制

- **实时**：配置 GitHub/GitLab Webhook，监听 push 事件触发增量更新
- **兜底**：每日定时全量校验，修复 Webhook 遗漏的情况
- **增量范围**：不只更新变更文件，需通过调用图谱找出所有受影响的 chunk 一并更新

### 2.2 AST 分块策略

使用 **Tree-sitter** 解析，以函数/类/方法为基本单元，禁止按字符截断。

| 代码单元 | 分块规则 |
|---|---|
| 函数 < 100 行 | 整体作为一个 chunk |
| 函数 100~300 行 | 拆为两段，每段均携带函数签名作为锚点 |
| 函数 > 300 行 | 仅 embed 签名 + docstring，函数体按逻辑块拆分 |
| 类 | 类签名 + 属性 + 方法列表作为独立 chunk，各方法体另存 |
| 文件顶层 | import 声明单独存储，供上下文扩展使用 |

### 2.3 Contextual Retrieval（入库前增强）

每个 chunk 入库前，调用 LLM 自动生成一段上下文描述，与代码一起 embed：

- 描述内容：该函数/类的用途、所属模块、在系统中的角色
- 目的：弥合用户自然语言提问与代码表达之间的语义鸿沟
- 成本控制：可用小模型（如 claude-haiku）批量处理，非关键路径

### 2.4 元数据设计

每个 chunk 携带以下元数据，支持精细过滤与上下文还原：

```
repo          仓库名称
file_path     文件路径
language      编程语言
chunk_type    类型（function / class / method / import）
symbol_name   函数名或类名
signature     函数签名（不含函数体）
imports       该文件的 import 列表
calls         该函数调用的其他函数（调用图谱，可选）
called_by     调用该函数的入口（调用图谱，可选）
last_commit   最近一次修改的 commit hash
commit_msg    最近一次 commit message
author        最近修改者
last_updated  最近更新时间
```

### 2.5 Embedding 模型

优先选用代码专用模型，效果明显优于通用模型：

| 场景 | 推荐模型 |
|---|---|
| 云端部署 | voyage-code-3（代码评测最强） |
| 本地私有化 | bge-m3（中英混合代码友好） |
| 备选通用 | text-embedding-3-large |

---

## 三、存储层

使用 **Qdrant** 作为向量数据库，原因：
- 原生支持 Payload 元数据过滤（按仓库、语言、时间过滤）
- 支持稀疏向量（BM25）与稠密向量同时存储，天然支持混合检索
- 开源可私有化部署

索引结构：
- **稠密向量索引**：voyage-code-3 生成的语义向量
- **稀疏向量索引**：BM25 关键词索引（函数名、变量名精确匹配）
- **Payload 索引**：对 repo、language、chunk_type、last_updated 建立过滤索引

---

## 四、检索层

### 4.1 查询改写

用户原始问题先经过 LLM 改写为 3 个角度不同的子查询，再分别检索后合并：

```
原始问题："支付失败后怎么重试"
改写为：
  → "payment retry logic implementation"
  → "transaction failure error handler"  
  → "retry mechanism payment service"
```

三路结果通过 **RRF（Reciprocal Rank Fusion）** 融合排序。

### 4.2 混合检索

每路查询同时走两条通道：
- **向量检索**：语义相似性，捕捉意图
- **BM25 检索**：关键词精确匹配，捕捉函数名/类名

两路结果再做一次 RRF 融合，取 Top-20 进入 Reranker。

### 4.3 上下文动态扩展

召回 Top-20 后，对每个 chunk 自动补充：
- 该函数所在文件的 import 声明
- 该函数直接调用的函数签名（第一层，不含函数体）
- 该函数的 called_by 入口路径
- commit message（辅助 LLM 理解近期改动意图）

### 4.4 Reranker 精排

输入格式：`查询 + 函数签名 + 函数体 + 上下文描述`，而非仅函数体。

| 场景 | 推荐 Reranker |
|---|---|
| 云端 | voyage-rerank-2（与 voyage-code-3 联合使用） |
| 本地私有化 | bge-reranker-v2-m3 |

精排后取 Top-5 注入 Agent 上下文。

---

## 五、调用图谱（可选，第二阶段）

调用图谱是提升跨仓库理解能力的关键，但构建成本较高，建议第二阶段实施。

**构建方式（按语言选工具）：**

| 语言 | 工具 |
|---|---|
| Python | ast 模块 + 自定义解析 |
| Go | golang.org/x/tools/go/callgraph |
| Java | JavaParser |
| 通用 | Tree-sitter 提取函数调用关系 |

**轻量替代方案（第一阶段过渡）：**
召回函数后，自动拉取该函数所在文件的全部函数签名作为补充上下文，成本低，效果约为完整图谱的 60%。

---

## 六、Agent 接口设计

对外暴露以下工具供 AI Agent 调用：

| 工具名 | 功能 |
|---|---|
| `search_code(query, repo?, language?)` | 语义搜索，支持按仓库/语言过滤 |
| `get_function(symbol_name, repo?)` | 按函数名精确获取函数体 |
| `get_callers(symbol_name)` | 找所有调用该函数的地方 |
| `get_callees(symbol_name)` | 找该函数调用了哪些函数 |
| `get_file_structure(file_path)` | 获取文件的类/函数列表（不含函数体） |
| `get_recent_changes(repo, days?)` | 获取近期变更的函数列表 |

---

## 七、实施路线图

### 第一阶段（核心能力，2~3 周）
- 搭建 AST 分块 + Webhook 增量索引管道
- 接入 voyage-code-3 embedding + Qdrant 存储
- 实现混合检索（向量 + BM25）+ RRF 融合
- 暴露基础 Agent 工具接口

### 第二阶段（召回质量优化，1~2 周）
- 加入 Contextual Retrieval（入库前 LLM 描述生成）
- 加入查询改写（多子查询 + RRF）
- 接入 Reranker 精排
- 优化大函数分块策略

### 第三阶段（跨仓库深度理解，按需）
- 构建调用图谱（替换第一阶段的文件级轻量方案）
- 实现 `get_callers` / `get_callees` 精确接口
- 增量更新扩展至调用链级别

---

## 八、评估体系

上线后持续监控以下指标：

| 指标 | 说明 |
|---|---|
| Recall@5 | Top-5 结果中包含目标函数的比例 |
| MRR | 目标函数的平均排名倒数 |
| 索引延迟 | 从 push 到可检索的时间 |
| 检索延迟 | P95 端到端检索耗时 |

建议维护一个**离线评测集**：收集 50~100 个真实问题 + 标准答案函数，每次改动后跑一遍评测，防止优化某个环节时劣化其他环节。