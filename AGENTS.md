# Workspace Rules (`learn_ai`)

1. **远程仓库自动同步（Auto-Sync Remote）**：
   - 在本工作区（`c:\Users\quinn\workspace\learn_ai`）中，每当新建或更新学习笔记（`notes/*.md`）、配图资源（`notes/assets/*.png`）、目录索引或主指南文件后，必须在同一轮任务收尾阶段自动完成 `git add`、`git commit` 并执行 `git push origin main` 同步至远程仓库（`https://github.com/qhc99/learn_ai.git`），无需每次等待用户手动要求推送。
   - 保持 `.gitignore` 对本地大型/版权 `*.pdf` 文件的排除规则，严禁将根目录下的 `.pdf` 书籍纳入 Git 追踪。
