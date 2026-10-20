# 上传到 GitHub 手把手教程（私密仓库 + 拉队友）

本教程假设你已完成本地提交（`git log` 有记录），且已安装 Git 并登录 GitHub 账号。

## 第 0 步：确认本地仓库已就绪

在项目根目录打开终端，确认分支为 `main` 且工作区干净：

```bash
cd D:\brat\Agent4Data
git status          # 应显示 nothing to commit / clean
git log --oneline   # 应有 3+ 条提交记录
```

> 若 `git status` 有未提交改动，先 `git add -A && git commit -m "..."` 提交。

---

## 第 1 步：在 GitHub 网页新建「私有」仓库

1. 打开 <https://github.com> 并登录。
2. 点右上角 **「+」→「New repository」**（或直接访问 <https://github.com/new>）。
3. 填写：
   - **Repository name**：`Agent4Data`（或任意英文名，如 `product-doc-agent`）
   - **Description**（可选）：`基于产品文档的大模型智能体（软件课程设计）`
   - **可见性**：选 **Private**（私有）⚠️ 务必选私有
   - 其余（README / .gitignore / license）**全部不要勾选**（本地已有，避免冲突）
4. 点 **Create repository**。

---

## 第 2 步：关联本地仓库并推送

在本地终端执行（把 `你的用户名` 换成你的 GitHub 用户名）：

```bash
cd D:\brat\Agent4Data

# 关联远程仓库（复制 GitHub 新建成功后页面上的 HTTPS 地址）
git remote add origin https://github.com/你的用户名/Agent4Data.git

# 推送（首次用 -u 建立追踪）
git push -u origin main
```

- 若提示登录：GitHub 已不支持密码推送，请用 **Personal Access Token** 或 **浏览器登录窗口**。
- 最简单：安装 GitHub Desktop 或执行 `git push` 后按弹窗授权；或用 Token：
  1. GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token
  2. 勾选 `repo` 权限，生成后复制
  3. 推送时密码处粘贴该 Token（Windows 会记住，之后无需再输）

推送成功后刷新 GitHub 页面，应能看到全部代码（`src/`、`scripts/`、`tests/`、`docs/` 等）。

> 注意：`data/manuals/`（16 份产品手册 PDF）现已**纳入版本控制**，会随仓库一起上传；
> 请确认这些厂商手册允许你上传（课设内部使用一般没问题，公开/私密仓库自行权衡版权）。
> `index/`（建库产物）仍在 `.gitignore` 中，队友拉取后自行重建即可。

---

## 第 3 步：拉队友 Maxiaofei328（协作者）

私有仓库只有被邀请为协作者才能访问。操作：

1. 打开你的仓库页面 → 顶部 **Settings**。
2. 左侧栏 **Collaborators**（在 Access 分组下，旧版叫「Collaborators」）。
3. 点 **Add people**，输入队友的 GitHub 用户名：`Maxiaofei328`
4. 点 **Add Maxiaofei328 to this repository**。
5. 队友会收到 GitHub 邮件/通知，**接受邀请**后即可访问（私有仓库协作者无需付费，仅你可邀请）。

> 若提示“This repository is part of a free plan / 无法邀请”：
> - 确认仓库是 **Private**；
> - 用队友的**用户名**（不是邮箱、不是昵称），`Maxiaofei328` 需与对方 GitHub 用户名完全一致。

---

## 第 4 步：队友拉取与协作

队友在自己电脑上：

```bash
git clone https://github.com/你的用户名/Agent4Data.git
cd Agent4Data
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
# 放入产品手册 PDF 到 data/manuals/（若仓库已含则无需），再建库：
python scripts/build_index.py
python scripts/run_ui.py
```

日常协作（队友提交 → 你拉取）：

```bash
git pull origin main            # 拉取最新
git add -A && git commit -m "..."   # 提交自己的改动
git push origin main            # 推送
```

> 两人同时改同一文件可能冲突，尽量分工到不同文件（例如一人做 `dense.py`、一人做 `ui.py`），
> 冲突时用 `git pull` 后手动合并。

---

## 常见问题

| 现象 | 解决 |
|---|---|
| `git push` 提示认证失败 | 用 Personal Access Token 替代密码（见第 2 步） |
| `fatal: remote origin already exists` | `git remote set-url origin <新地址>` |
| 队友看不到仓库 | 确认是 Private 且已 Add people，并让对方接受邀请 |
| 想把 PDF 从仓库移除 | 在 `.gitignore` 加回 `data/manuals/`，再 `git rm -r --cached data/manuals` |
| 默认分支是 master | `git branch -M main` 后再推送 |
