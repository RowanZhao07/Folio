# 将当前 Folio 上传到 GitHub 主分支

目标是已有私有仓库 [RowanZhao07/Folio](https://github.com/RowanZhao07/Folio)，分支为 `main`。本次整理已为解压目录补齐 Git 历史，并将 `origin` 指向该仓库；本地软件改动保留为未提交内容，由你检查后提交和推送。

## 1. 进入当前项目

在 PowerShell 执行：

```powershell
Set-Location 'C:\Users\Lenovo\Documents\Codex\2026-10-24\https-github-com-rowanzhao07-folio-https\outputs\Folio-main'
git status --short --branch
git remote -v
git diff --stat
```

其他电脑应使用自己的项目路径。当前应位于 `main`，远程为 `https://github.com/RowanZhao07/Folio.git`。不要再次 `git init`、重新添加 `origin`，或把现有私有仓库改成公开。

GitHub 登录和提交署名是两件事：登录账号需要拥有仓库写权限；提交署名是保存在提交记录中的姓名和邮箱。

## 2. 设置提交署名

如果这份本地仓库尚未设置署名，依次输入你的姓名或 GitHub 用户名、邮箱。邮箱可使用 GitHub **Settings → Emails** 中显示的完整 `noreply` 邮箱。这里仅设置当前仓库。

```powershell
git config user.name (Read-Host '提交署名：姓名或 GitHub 用户名')
git config user.email (Read-Host '提交邮箱：GitHub 邮箱或完整 noreply 邮箱')
```

## 3. 检查并提交

```powershell
git diff
git add --all
git diff --cached --stat
git diff --cached --name-only
```

`git diff` 查看已修改文件的具体差异；新增文件在 `git add` 后可用 `git diff --cached` 一并检查。需要上传的是源码、界面、测试、配图/OCR 标注、说明、启动脚本及原有手册/课程文件；模型、索引、虚拟环境、会话数据库、日志和临时脚本由 `.gitignore` 排除。

确认后：

```powershell
git commit -m "Improve Folio manual retrieval, figures and local setup"
```

出现 `nothing to commit` 表示没有新的待提交修改，可先用 `git status` 和 `git log -1 --oneline` 核对已有提交。

## 4. 推送到 main

```powershell
git push -u origin main
```

首次认证使用 Git Credential Manager 打开的浏览器，用有该私有仓库写权限的账号登录。不要将密码或访问令牌写入代码、命令中的仓库地址或聊天。

成功时应显示 `main -> main`；再执行：

```powershell
git status --short --branch
git log -1 --oneline
git ls-remote origin refs/heads/main
```

工作区应无待提交文件，本地最新提交与远程 `main` 的提交哈希应一致。刷新 [GitHub 仓库](https://github.com/RowanZhao07/Folio) 查看最新文件。

## 常见情况

- **远程已有新提交 / non-fast-forward**：先确保当前改动已经提交，再执行 `git pull --rebase origin main`；成功且测试通过后重新 `git push`。遇到冲突时先处理冲突，不继续盲目执行后续命令；`git rebase --abort` 可以取消本次变基。不要使用强制推送。
- **403 / Permission denied**：登录账号可能没有写权限，请仓库所有者授予协作者权限后再推送。
- **主分支保护阻止直接推送**：遵循仓库规则，通过功能分支和 Pull Request 合并到 `main`。
- **误加入文件**：`git restore --staged 文件路径` 只取消暂存，保留本地文件。

## 以后日常更新

工作区干净时先更新，再修改：

```powershell
git switch main
git pull --ff-only origin main
# 修改并验证后：
git add --all
git diff --cached --stat
git commit -m "Describe the change"
git push origin main
```

队友首次使用时克隆已有仓库，然后按 [README](../README.md#新环境安装与建库) 准备自己的环境、模型和索引；不要复制本机 `.venv` 或日常对话数据库。
