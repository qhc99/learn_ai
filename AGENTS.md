# Workspace Rules (`learn_ai`)

1. **远程仓库自动同步（Auto-Sync Remote）**：
   - 在本工作区（`c:\Users\quinn\workspace\learn_ai`）中，每当新建或更新学习笔记（`notes/*.md`）、配图资源（`notes/assets/*.png`）、目录索引或主指南文件后，必须在同一轮任务收尾阶段自动完成 `git add`、`git commit` 并执行 `git push origin main` 同步至远程仓库（`https://github.com/qhc99/learn_ai.git`），无需每次等待用户手动要求推送。
   - 保持 `.gitignore` 对本地大型/版权 `*.pdf` 文件的排除规则，严禁将根目录下的 `.pdf` 书籍纳入 Git 追踪。

2. **用户提问与延伸解答自动归档（Auto-Archive Q&A into Notes）**：
   - 当用户在对话中提出关于概念机制、边界条件或跨模块关联的追问，且该解答尚未包含在现有 `notes/*.md` 笔记中时，必须在回答问题的同一轮自动将核心解答与配套图示沉淀至对应章节笔记末尾（作为延伸问答/章节补充）或归档入跨模块专题笔记 `notes/QA_core_mechanisms_and_intuitions.md`，避免高价值原理讨论仅停留在临时对话流中。
