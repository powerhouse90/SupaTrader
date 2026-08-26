' SupaTrader Zero-Window Hidden Background Launcher
Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
currentDir = fso.GetParentFolderName(WScript.ScriptFullName)
repoDir = fso.GetParentFolderName(currentDir)
pythonExe = repoDir & "\.venv\Scripts\python.exe"
serviceScript = repoDir & "\src\daemon\service.py"

' Run headless without console window (0 = hide window)
WshShell.Run """" & pythonExe & """ """ & serviceScript & """", 0, False