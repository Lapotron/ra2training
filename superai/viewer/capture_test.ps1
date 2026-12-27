# Save only the test viewer's own client area.
param([int64]$Window,[int]$Owner)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class ReplayTestCapture {
    [DllImport("user32.dll")] public static extern IntPtr SetThreadDpiAwarenessContext(IntPtr level);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr hwnd,out RECT rect);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hwnd,out int id);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int x,y,w,h; }
}
'@
$null=[ReplayTestCapture]::SetThreadDpiAwarenessContext([IntPtr](-4))
$handle=[IntPtr]$Window
$rect=New-Object ReplayTestCapture+RECT
[int]$processId=0
$null=[ReplayTestCapture]::GetWindowThreadProcessId($handle,[ref]$processId)
if ($Owner -ne $processId -or !( [ReplayTestCapture]::GetClientRect($handle,[ref]$rect) )) {throw 'Window changed'}
$image=New-Object System.Drawing.Bitmap($rect.w,$rect.h)
$graphics=[System.Drawing.Graphics]::FromImage($image)
$dc=$graphics.GetHdc()
try {
    if (![ReplayTestCapture]::PrintWindow($handle,$dc,3)) {throw 'Viewer capture failed'}
} finally { $graphics.ReleaseHdc($dc); $graphics.Dispose() }
$image.Save("$PSScriptRoot\..\runtime\test-replay-window.png",[System.Drawing.Imaging.ImageFormat]::Png)
$image.Dispose()

