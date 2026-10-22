# 上传 Folio 到私密 GitHub 仓库

项目已在本地 Git 的 `main` 分支保存。以下步骤由你操作；当前没有关联远程仓库，也没有上传或发送邀请。

## 1. 确认本地版本

在 PowerShell 中执行：

```powershell
Set-Location 'D:\brat\Agent4Data'
git status
git log -3 --oneline
git remote -v
```

预期：分支为 `main`，显示 `working tree clean`，能看到 v0.5 修复提交，最后一条命令暂无输出。若出现新的未提交修改，先查看 `git diff`，确认要提交哪些文件。

代码、测试、评测记录、16 份手册、课程文件和圆脸 Logo 随仓库上传；模型、索引、虚拟环境、会话数据库和本地环境配置不上传。队友需要按 README 安装并建库。

## 2. 你在网页创建 Private 仓库

打开 [GitHub 新建仓库](https://github.com/new)，登录你的账号：

1. **Owner** 选你自己。
2. **Repository name** 建议填写 `folio`。
3. 描述可填 `Local product-manual assistant with cited answers`。
4. 可见性选 **Private**。
5. **Add README** 关闭，`.gitignore` 和 `license` 都选不添加。本地已经有内容，远程先保持空仓库。
6. 点 **Create repository**。创建后复制页面中的 **HTTPS** 仓库地址。

预期地址形如 `https://github.com/你的账号/folio.git`。这是你的仓库地址，不是队友主页地址。[GitHub 官方建库说明](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)

## 3. 关联并上传

把下面的 `YOUR_ACCOUNT` 替换为你自己的 GitHub 用户名；若用了其他仓库名，也替换 `folio`：

```powershell
Set-Location 'D:\brat\Agent4Data'
git remote add origin https://github.com/YOUR_ACCOUNT/folio.git
git remote -v
git push -u origin main
```

`git remote -v` 应显示你刚建的地址。首次推送若打开浏览器认证，登录拥有该仓库的账号，按 Git Credential Manager 提示完成。不要把登录密码或令牌写进代码、远程地址或聊天。

完成后终端应显示 `main -> main`，并建立 `origin/main` 跟踪。刷新仓库网页，应看到 **Private** 标记、代码和 README 的圆脸 Logo。[GitHub 官方上传说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

如果提示 `origin already exists`，先运行 `git remote -v` 核对；地址正确就直接推送，确认地址错误后才执行 `git remote set-url origin 你的正确HTTPS地址`。若提示远程已有提交，先停下查看原因，不使用强制推送。

## 4. 邀请 Maxiaofei328

在你新建的仓库页面中：

1. 打开 **Settings**。
2. 左侧 **Access → Collaborators**。
3. 点 **Add people**，输入 `Maxiaofei328`，核对是 [该账号](https://github.com/Maxiaofei328)。
4. 选择该用户，点 **Add Maxiaofei328 to folio**。
5. 让队友打开 GitHub 邀请邮件并接受。接受后，队友用自己的账号才能访问、克隆和提交这个私密仓库。

预期：Collaborators 页面由等待邀请变为已加入。个人私密仓库可以邀请协作者，GitHub Free 也支持。[GitHub 官方邀请说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

## 5. 队友克隆与启动

队友接受邀请后，在自己的 PowerShell 执行：

```powershell
git clone https://github.com/YOUR_ACCOUNT/folio.git
Set-Location folio
```

接着依次完成 [README 的新环境安装、模型下载和建库](../README.md#新环境安装与建库)，再运行 `scripts/run_ui.py`。不要复制你电脑上的 `.venv` 或会话数据库。手册已包含在仓库中，无需重复放入。

预期：浏览器打开 `http://127.0.0.1:7860`，等待侧栏显示模型已就绪。无 NVIDIA GPU 的机器可使用 CPU，但本报告中的 GPU 延迟不能代表队友电脑的速度。

## 6. 两个人日常协作

开始新任务前，确保当前改动已妥善保存，然后更新主分支并创建功能分支：

```powershell
git switch main
git pull --ff-only
git switch -c feature/your-change
```

修改后查看差异，按文件提交，例如：

```powershell
git diff
git add src/intent.py tests/test_quality.py
git commit -m "Improve intent handling"
git push -u origin feature/your-change
```

在 GitHub 点 **Compare & pull request**，由另一位队友检查改动和测试结果，再合并到 `main`。下一次工作先拉取最新主分支；不同任务使用不同分支。
