# SOP：GitHub 连接器报 403 时，改用浏览器建仓/提交

- 记录人：刘希泽（组长）
- 环境：WorkBuddy + Edge 浏览器（已登录 GitHub 账号 koilxz）
- 出现场景：用 WorkBuddy 的 GitHub 连接器创建仓库或推送文件时

## 现象

调用 GitHub 连接器 `create_repository` 或 `push_files`，返回：

```
403 Resource not accessible by integration
```

即：连接器能**读**（列仓库、读文件、读账号），但**写不了**（建仓、推文件都被拒）。这不是账号没登录，而是 GitHub App 集成的权限限制。

## 原因

WorkBuddy 绑定的 GitHub 连接器是 GitHub App 形式，其授权范围只包含读权限，不包含 `administration`（建仓）和 `contents:write`（写文件）。所以越权操作一律 403。

## 解决步骤（已验证可行）

**核心思路：绕开连接器的写权限，直接操控已登录的浏览器完成。**

1. 确认浏览器已登录 GitHub：打开 Edge，地址栏访问 `https://github.com`，右上角能看到自己的头像。
2. 让 WorkBuddy 用浏览器控制能力（browser-use）接管该标签页：
   - 先 `browsers_list` 找到 Edge；
   - `user_open_tabs` 找到 GitHub 标签页；
   - `tabs_claim` 认领它。
3. **建仓库**：访问 `https://github.com/new`
   - 填仓库名、描述；
   - 可见性选 Public；
   - **不要勾选** Add README / .gitignore / license（保持空仓库）；
   - 点「创建仓库」。
4. **提交文件**（两种方式）：
   - **方式 A（推荐，可批量）**：命令行 git 推送。本机 git 配置了 `credential.helper=manager`，首次推送会自动弹窗授权，之后就记住了：
     ```
     git clone https://github.com/<用户>/<仓库>.git temp
     # 把文件复制进 temp
     cd temp && git add -A && git commit -m "说明" && git push origin main
     ```
   - **方式 B（纯浏览器）**：访问 `https://github.com/<用户>/<仓库>/new/main?filename=路径/文件名.md`，在编辑器粘贴内容，点「提交更改」→「Commit changes」。适合单个小文件。

## 预防

- 建仓/推文件前先试一次连接器写操作；403 就直接切浏览器，别反复试。
- 大批量文件优先用方式 A（git 命令行），一次推完，比网页逐个粘贴快得多。

## 可复用的提示词（给 WorkBuddy 用）

```
我要往 GitHub 提交文件，但 GitHub 连接器报 403 Resource not accessible by integration。
请改用浏览器方式：
1. 先确认 Edge 已登录 GitHub（访问 github.com 看是否已登录）；
2. 用浏览器控制认领 GitHub 标签页；
3. 如果需要建仓，访问 github.com/new 建一个 Public 空仓库（不勾 README）；
4. 如果只是提交文件，优先用本机 git 命令行：clone → 复制文件 → add → commit → push，
   凭据管理器会自动弹窗授权，你登录一次即可。
```

## 补充：建仓后清空临时目录

推送完成后，删掉本地的临时 clone 目录，避免占空间。

---

## 附：自动化建仓的操作要点（本次实测）

| 步骤 | 操作 | 注意 |
| --- | --- | --- |
| 1 | `browsers_list` → 选 Edge | 需要 extension 版才复用登录态 |
| 2 | `user_open_tabs` → 找 github.com 标签 | 记下 tab_id |
| 3 | `tabs_claim` 认领 | 未认领不能操作 |
| 4 | `tab_goto` → `github.com/new` | — |
| 5 | `dom_cua_get_visible_dom` 读表单 | 确认 Owner 是自己的账号 |
| 6 | 点仓库名输入框 → `dom_cua_type` 输入名字 | 中文名可用，但 URL 里需编码 |
| 7 | 滚动到底 → 点「创建仓库」 | 用 `cua_click` 按坐标 |
| 8 | `tab_url` 验证跳转 | URL 变成 `/<用户>/<仓库>` 即成功 |
