# Raw Data Directory

本目录用于存放不可变原始数据文件。

## 约定

1. 严禁直接编辑或覆写本目录下的任何数据文件。
2. 所有数据文件及本地校验指纹 `CHECKSUMS.sha256` 均由仓库根目录 `.gitignore` 屏蔽，不进入 Git 提交历史。
3. 本机文件完整性指纹记录在 `CHECKSUMS.sha256` 中，使用 PowerShell 校验示例：

```powershell
Get-FileHash -Algorithm SHA256 -Path .\data\raw\*.xlsx
```
