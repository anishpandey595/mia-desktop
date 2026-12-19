$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($env:windir) -and -not [string]::IsNullOrWhiteSpace($env:SystemRoot)) {
  $env:windir = $env:SystemRoot
}
$writer = [IO.StreamWriter]::new([Console]::OpenStandardOutput(), [Text.UTF8Encoding]::new($false))
$writer.AutoFlush = $true

$wpf = [IO.Path]::Combine([Runtime.InteropServices.RuntimeEnvironment]::GetRuntimeDirectory(), 'WPF')
$references = foreach ($lib in 'WindowsBase', 'UIAutomationTypes', 'UIAutomationClient') {
  $file = [IO.Path]::Combine($wpf, $lib + '.dll')
  [void][Reflection.Assembly]::LoadFrom($file)
  $file
}
[void][Reflection.Assembly]::LoadWithPartialName('System.Web.Extensions')
$json = New-Object Web.Script.Serialization.JavaScriptSerializer
$json.MaxJsonLength = 4194304

$csharpSrc = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Windows;
using System.Windows.Automation;

public sealed class ControlInfo {
  public string id, role, name;
  public double x, y, width, height;

  public bool Same(ControlInfo other) {
    return other != null && id == other.id && role == other.role && name == other.name &&
      x == other.x && y == other.y && width == other.width && height == other.height;
  }
}

public sealed class BrowserTab {
  public string id, name;
  public bool selected;
  public int[] header, close;
}

public sealed class ActiveWindow {
  [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] static extern int GetWindowThreadProcessId(IntPtr window, out int pid);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr window);
  [DllImport("user32.dll")] static extern bool IsWindowEnabled(IntPtr window);
  [DllImport("user32.dll")] static extern bool IsIconic(IntPtr window);
  [DllImport("user32.dll")] static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
  [DllImport("user32.dll")] static extern IntPtr GetAncestor(IntPtr window, int flags);
  [DllImport("user32.dll")] static extern IntPtr WindowFromPoint(Pixel point);
  struct Pixel { public int x, y; }

  public string window = "";
  public string app = "";
  public bool dpi_aware = false;
  public bool skipped_self = false;
  public List<ControlInfo> controls = new List<ControlInfo>();
  readonly IntPtr handle;
  readonly int owner, self;
  readonly AutomationElement root;
  readonly CacheRequest cache = new CacheRequest();
  readonly TreeWalker walker = TreeWalker.ControlViewWalker;
  readonly Stopwatch timer = Stopwatch.StartNew();
  int remaining = 512;
  AutomationElement target;

  static string Identity(AutomationElement element, string prefix) {
    int[] id = element.GetRuntimeId();
    if (id == null || id.Length == 0) throw new InvalidOperationException("Missing RuntimeId");
    using (var sha = SHA256.Create()) {
      var bytes = Encoding.UTF8.GetBytes(prefix + ":" + String.Join(".", id));
      return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }
  }

  public ActiveWindow(int self) {
    this.self = self;
    dpi_aware = SetThreadDpiAwarenessContext(new IntPtr(-4)) != IntPtr.Zero;
    handle = GetForegroundWindow();
    GetWindowThreadProcessId(handle, out owner);
    if (self > 0 && owner == self) {
      skipped_self = true;
      return;
    }
    if (owner <= 0 || !Active()) return;
    root = AutomationElement.FromHandle(handle);
    if (root == null || (self > 0 && root.Current.ProcessId == self) || root.Current.IsPassword || root.Current.IsOffscreen) {
      skipped_self = true;
      root = null;
      return;
    }
    using (var proc = Process.GetProcessById(owner)) {
      app = proc.ProcessName + ".exe";
      window = Identity(root, owner + ":" + proc.StartTime.Ticks + ":" + handle);
    }
    cache.Add(AutomationElement.ControlTypeProperty);
    cache.Add(AutomationElement.ProcessIdProperty);
    cache.Add(AutomationElement.IsPasswordProperty);
    cache.Add(AutomationElement.IsOffscreenProperty);
    cache.Add(AutomationElement.IsEnabledProperty);
    cache.Add(AutomationElement.BoundingRectangleProperty);
    cache.Add(AutomationElement.NameProperty);
    cache.Add(AutomationElement.IsTogglePatternAvailableProperty);
    cache.Add(AutomationElement.IsKeyboardFocusableProperty);
    cache.Add(AutomationElement.IsTextPatternAvailableProperty);
  }

  public bool Ready() {
    return root != null && !skipped_self && Active();
  }

  public bool Active() {
    int pid;
    return handle != IntPtr.Zero && GetForegroundWindow() == handle &&
      GetWindowThreadProcessId(handle, out pid) != 0 && pid == owner &&
      IsWindowVisible(handle) && IsWindowEnabled(handle) && !IsIconic(handle);
  }

  bool Allowed(AutomationElement element) {
    var info = element.Cached;
    var type = info.ControlType;
    return info.ProcessId > 0 && (self <= 0 || info.ProcessId != self) && info.IsEnabled && !info.IsPassword && !info.IsOffscreen &&
      type != ControlType.Spinner && type != ControlType.Window;
  }

  static bool IsWebComposerCached(AutomationElement element) {
    if (element == null) return false;
    var type = element.Cached.ControlType;
    if (type != ControlType.Group && type != ControlType.Document) return false;
    bool focusable = true.Equals(element.GetCachedPropertyValue(AutomationElement.IsKeyboardFocusableProperty));
    bool hasText = true.Equals(element.GetCachedPropertyValue(AutomationElement.IsTextPatternAvailableProperty));
    return focusable && hasText;
  }

  static bool IsWebComposerCurrent(AutomationElement element) {
    if (element == null) return false;
    var type = element.Current.ControlType;
    if (type != ControlType.Group && type != ControlType.Document) return false;
    bool focusable = element.Current.IsKeyboardFocusable;
    bool hasText = true.Equals(element.GetCurrentPropertyValue(AutomationElement.IsTextPatternAvailableProperty));
    return focusable && hasText;
  }

  static bool Field(ControlType type) {
    return type == ControlType.Edit || type == ControlType.ComboBox;
  }

  static bool FieldCached(AutomationElement element) {
    return element != null && (Field(element.Cached.ControlType) || IsWebComposerCached(element));
  }

  static string Role(ControlType type) {
    if (Field(type)) return "field";
    if (type == ControlType.Button) return "button";
    if (type == ControlType.Hyperlink) return "link";
    if (type == ControlType.CheckBox) return "checkbox";
    if (type == ControlType.TabItem) return "tab";
    if (type == ControlType.RadioButton) return "radio";
    if (type == ControlType.MenuItem) return "menuitem";
    return null;
  }

  static string RoleCached(AutomationElement element) {
    if (element == null) return null;
    if (IsWebComposerCached(element)) return "field";
    return Role(element.Cached.ControlType);
  }

  static string RoleCurrent(AutomationElement element) {
    if (element == null) return null;
    if (IsWebComposerCurrent(element)) return "field";
    return Role(element.Current.ControlType);
  }

  AutomationElement Hit(int x, int y) {
    var hwnd = WindowFromPoint(new Pixel { x = x, y = y });
    if (hwnd == IntPtr.Zero || GetAncestor(hwnd, 2) != handle) return null;
    var element = AutomationElement.FromPoint(new Point(x, y));
    for (int i = 0; i < 4 && element != null; i++) {
      var type = element.Current.ControlType;
      if (type != ControlType.Text && type != ControlType.Image) return element;
      element = walker.GetParent(element);
    }
    return null;
  }

  bool Covers(AutomationElement hit, AutomationElement element) {
    if (Automation.Compare(element, hit)) return true;
    if (RoleCurrent(hit) != null) return false;
    var e = element;
    for (int i = 0; i < 40 && e != null; i++) {
      e = walker.GetParent(e);
      if (e == null) return false;
      if (Automation.Compare(e, hit)) return true;
      if (Automation.Compare(e, root)) return false;
    }
    return false;
  }

  AutomationElement Under(AutomationElement container, int x, int y) {
    var point = new Point(x, y);
    var stack = new Stack<KeyValuePair<AutomationElement, int>>();
    stack.Push(new KeyValuePair<AutomationElement, int>(container.GetUpdatedCache(cache), 0));
    AutomationElement best = null;
    double area = Double.MaxValue;
    int budget = 512;
    while (stack.Count > 0 && budget > 0 && timer.ElapsedMilliseconds < 600) {
      var pair = stack.Pop();
      if (pair.Value >= 32) continue;
      for (var c = walker.GetFirstChild(pair.Key, cache); c != null && budget-- > 0;
           c = walker.GetNextSibling(c, cache)) {
        var info = c.Cached;
        var box = info.BoundingRectangle;
        if (box.IsEmpty || !box.Contains(point) || !Allowed(c)) continue;
        if (RoleCached(c) != null && box.Width * box.Height < area) {
          best = c;
          area = box.Width * box.Height;
        }
        if (!FieldCached(c))
          stack.Push(new KeyValuePair<AutomationElement, int>(c, pair.Value + 1));
      }
    }
    return best;
  }

  ControlInfo Read(AutomationElement element) {
    var info = element.Cached;
    string role = RoleCached(element);
    var box = info.BoundingRectangle;
    if (role == null || box.IsEmpty || box.Width < 1 || box.Height < 1) return null;
    string name = info.Name;
    if (String.IsNullOrWhiteSpace(name)) {
      if (role == "field") name = "Text input";
      else return null;
    }
    if (name.Length > 96) return null;
    int x = checked((int)Math.Floor(box.X + box.Width / 2));
    int y = checked((int)Math.Floor(box.Y + box.Height / 2));
    var hit = Hit(x, y);
    if (hit == null || !Covers(hit, element)) return null;
    if (role == "button" && (bool)element.GetCachedPropertyValue(AutomationElement.IsTogglePatternAvailableProperty))
      role = "switch";
    return new ControlInfo {
      id = Identity(element, info.ProcessId.ToString()), role = role, name = name,
      x = box.X, y = box.Y, width = box.Width, height = box.Height
    };
  }

  bool Done() {
    return remaining <= 0 || timer.ElapsedMilliseconds >= 600 || controls.Count >= 96;
  }

  public void Walk() {
    if (!Ready()) return;
    Visit(root, 0);
  }

  void Visit(AutomationElement parent, int depth) {
    if (depth >= 32 || Done()) return;
    var node = walker.GetFirstChild(parent, cache);
    while (node != null && !Done()) {
      remaining--;
      if (Allowed(node)) {
        var row = Read(node);
        if (row != null) controls.Add(row);
        if (!FieldCached(node)) Visit(node, depth + 1);
      }
      if (Done()) return;
      node = walker.GetNextSibling(node, cache);
    }
  }

  AutomationElement Strip(AutomationElement parent, int depth) {
    if (depth >= 24) return null;
    for (var c = walker.GetFirstChild(parent, cache); c != null; c = walker.GetNextSibling(c, cache)) {
      if (--remaining <= 0) return null;
      var type = c.Cached.ControlType;
      if (!Allowed(c) || type == ControlType.Document || type == ControlType.ToolBar ||
          type == ControlType.Button || Field(type)) continue;
      if (type == ControlType.Tab) return c;
      var found = Strip(c, depth + 1);
      if (found != null) return found;
    }
    return null;
  }

  static int[] Center(AutomationElement el) {
    var r = el.Cached.BoundingRectangle;
    if (r.IsEmpty || r.Width < 3 || r.Height < 3) return null;
    return new int[] { (int)(r.X + r.Width / 2), (int)(r.Y + r.Height / 2) };
  }

  public List<BrowserTab> Tabs(string probe, bool header) {
    var tabs = new List<BrowserTab>();
    if (!Ready()) return tabs;
    if (String.IsNullOrEmpty(probe)) probe = null;
    var strip = Strip(root, 0);
    if (strip == null) return tabs;
    cache.Add(SelectionItemPattern.IsSelectedProperty);
    cache.Add(AutomationElement.NameProperty);
    cache.TreeScope = TreeScope.Subtree;
    var items = strip.GetUpdatedCache(cache).CachedChildren;
    foreach (AutomationElement tab in items) {
      if (tab.Cached.ControlType != ControlType.TabItem) continue;
      var row = new BrowserTab {
        id = Identity(tab, window), name = tab.Cached.Name,
        selected = true.Equals(tab.GetCachedPropertyValue(SelectionItemPattern.IsSelectedProperty)),
        header = Allowed(tab) ? Center(tab) : null
      };
      tabs.Add(row);
      if (row.header == null || (probe != null && probe != row.id)) continue;
      if (header) {
        var p = row.header;
        var top = Hit(p[0], p[1]);
        if (top == null || !Automation.Compare(top, tab)) row.header = null;
        continue;
      }
      foreach (AutomationElement button in tab.CachedChildren) {
        if (button.Cached.ControlType != ControlType.Button || !Allowed(button)) continue;
        var cname = (button.Cached.Name ?? "").Trim().ToLowerInvariant();
        if (cname != "close" && cname != "close tab" && cname != "\u092c\u0902\u0926 \u0915\u0930\u0947\u0902" && cname != "\u091f\u0948\u092c \u092c\u0902\u0926 \u0915\u0930\u0947\u0902") continue;
        var p = Center(button);
        if (p == null || !tab.Cached.BoundingRectangle.Contains(new Point(p[0], p[1]))) continue;
        if (probe != null) {
          var top = Hit(p[0], p[1]);
          if (top == null || !Automation.Compare(top, button)) continue;
        }
        row.close = p;
        break;
      }
    }
    return tabs;
  }

  public void Probe(int x, int y) {
    if (!Ready()) return;
    var hit = Hit(x, y);
    if (hit == null) return;
    if (RoleCurrent(hit) == null) {
      hit = Under(hit, x, y);
      if (hit == null) return;
    }
    var node = hit.GetUpdatedCache(cache);
    var ancestor = node;
    for (int depth = 0; depth < 32 && ancestor != null; depth++) {
      if (!Allowed(ancestor)) return;
      ancestor = walker.GetParent(ancestor, cache);
      if (ancestor != null && Automation.Compare(ancestor, root)) {
        var row = Read(node);
        object pattern;
        if (row != null && (row.role != "button" ||
            node.TryGetCurrentPattern(InvokePattern.Pattern, out pattern))) {
          target = node;
          controls.Add(row);
        }
        return;
      }
    }
  }

  public bool Press() {
    object pattern;
    if (!Ready() || target == null || controls.Count != 1 || controls[0].role != "button" ||
        !target.TryGetCurrentPattern(InvokePattern.Pattern, out pattern)) return false;
    var current = target.GetUpdatedCache(cache);
    if (!Allowed(current) || !controls[0].Same(Read(current)) ||
        !current.Current.IsEnabled || !Active()) return false;
    ((InvokePattern)pattern).Invoke();
    return true;
  }
}
'@

$sha = [Security.Cryptography.SHA256]::Create()
try {
  $hashHex = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($csharpSrc))) -replace '-', '').Substring(0, 16).ToLowerInvariant()
} finally {
  $sha.Dispose()
}
$tempRoot = if (-not [string]::IsNullOrWhiteSpace($env:TEMP)) { $env:TEMP } else { [IO.Path]::GetTempPath() }
$cacheDll = [IO.Path]::Combine($tempRoot, "mia_uia_helper_$hashHex.dll")

if (Test-Path -LiteralPath $cacheDll) {
  [void][Reflection.Assembly]::LoadFrom($cacheDll)
} else {
  $tmpDll = [IO.Path]::Combine($tempRoot, "mia_uia_helper_${hashHex}_$PID.tmp.dll")
  try {
    Add-Type -ReferencedAssemblies $references -TypeDefinition $csharpSrc -OutputAssembly $tmpDll -ErrorAction Stop
    try {
      [IO.File]::Move($tmpDll, $cacheDll)
    } catch {
      if (Test-Path -LiteralPath $tmpDll) { Remove-Item -LiteralPath $tmpDll -Force -ErrorAction SilentlyContinue }
    }
    if (Test-Path -LiteralPath $cacheDll) {
      [void][Reflection.Assembly]::LoadFrom($cacheDll)
    } else {
      Add-Type -ReferencedAssemblies $references -TypeDefinition $csharpSrc
    }
  } catch {
    if (Test-Path -LiteralPath $tmpDll) { Remove-Item -LiteralPath $tmpDll -Force -ErrorAction SilentlyContinue }
    Add-Type -ReferencedAssemblies $references -TypeDefinition $csharpSrc
  }
}

$line = [Console]::ReadLine()
if ($null -eq $line) { exit 0 }
$request = $json.DeserializeObject($line)
$selfPid = 0
if ($null -ne $request['self']) { $selfPid = [int]$request['self'] }
$view = [ActiveWindow]::new($selfPid)

if ($request['tabs']) {
  while ($null -ne $request) {
    try {
      $probeId = $null
      if ($null -ne $request['probe']) { $probeId = [string]$request['probe'] }
      $hdrOnly = [bool]$request['header']
      $tabs = $view.Tabs($probeId, $hdrOnly)
      $writer.WriteLine($json.Serialize(@{
        window = $view.window
        app = $view.app
        dpi_aware = $view.dpi_aware
        skipped_self = $view.skipped_self
        tabs = $tabs
      }))
    } catch {
      $writer.WriteLine('null')
    }
    $line = [Console]::ReadLine()
    if ($null -eq $line) { exit 0 }
    $request = $json.DeserializeObject($line)
    $selfPid = 0
    if ($null -ne $request['self']) { $selfPid = [int]$request['self'] }
    $view = [ActiveWindow]::new($selfPid)
  }
  exit 0
}

if ($request['window']) {
  if ($view.window -cne [string]$request['window']) { exit 1 }
  $view.Probe([int]$request['x'], [int]$request['y'])
} else {
  $view.Walk()
}

$out = @{
  window = $view.window
  app = $view.app
  dpi_aware = $view.dpi_aware
  skipped_self = $view.skipped_self
  controls = $view.controls
}
$writer.WriteLine($json.Serialize($out))
if ($request['press'] -and [Console]::ReadLine() -ceq 'invoke') {
  $writer.WriteLine($view.Press().ToString().ToLowerInvariant())
}
