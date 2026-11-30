import { homedir } from 'node:os'
import { run, sleep, which, type RunOptions } from './exec.js'
import { macModifierFlags, toMacKey } from './keys.js'
import {
  ComputerBackendError,
  fitWithin,
  interpolatePath,
  type ComputerBackend,
  type ComputerBackendStatus,
  type ComputerCallOptions,
  type ComputerCapabilityStatus,
  type ComputerCaptureRequest,
  type ComputerCaptureResult,
  type ComputerClickRequest,
  type ComputerDragRequest,
  type ComputerElementsRequest,
  type ComputerElementsResult,
  type ComputerFocusResult,
  type ComputerKeyChord,
  type ComputerLaunchRequest,
  type ComputerLaunchResult,
  type ComputerMoveRequest,
  type ComputerRect,
  type ComputerScrollRequest,
  type ComputerTypeRequest,
  type ComputerTypeResult,
  type ComputerWindowInfo,
  type ComputerWindowTarget,
} from './types.js'

const APP_ROLE_NAMES: Record<string, string> = {
  notepad: 'TextEdit',
  calculator: 'Calculator',
  paint: 'Preview',
}
const FILE_MANAGER_ROLES = new Set(['explorer', 'files', 'file-manager', 'finder'])

export const MAC_AX_ROLE_MAP: Record<string, string[]> = {
  Button: ['AXButton', 'AXMenuButton', 'AXDisclosureTriangle'],
  ListItem: ['AXRow', 'AXCell', 'AXImage'],
  TreeItem: ['AXOutlineRow'],
  Edit: ['AXTextField', 'AXTextArea', 'AXSearchField', 'AXSecureTextField'],
  Text: ['AXStaticText', 'AXHeading'],
  MenuItem: ['AXMenuItem', 'AXMenuBarItem'],
  TabItem: ['AXTab', 'AXRadioButton'],
  CheckBox: ['AXCheckBox'],
  RadioButton: ['AXRadioButton'],
  Hyperlink: ['AXLink'],
  ComboBox: ['AXPopUpButton', 'AXComboBox'],
  Slider: ['AXSlider', 'AXScrollBar'],
}

export const MAC_JXA_SCRIPT = String.raw`
ObjC.import('CoreGraphics');
ObjC.import('AppKit');
ObjC.import('ApplicationServices');

var HID_TAP = 0;
var EV = { leftDown: 1, leftUp: 2, rightDown: 3, rightUp: 4, moved: 5, leftDragged: 6, rightDragged: 7, otherDown: 25, otherUp: 26, otherDragged: 27 };
var BUTTONS = {
  left: { index: 0, down: EV.leftDown, up: EV.leftUp, dragged: EV.leftDragged },
  right: { index: 1, down: EV.rightDown, up: EV.rightUp, dragged: EV.rightDragged },
  middle: { index: 2, down: EV.otherDown, up: EV.otherUp, dragged: EV.otherDragged }
};

function attempt(fn, fallback) {
  try { return fn(); } catch (error) { return fallback; }
}

function postMouse(type, x, y, buttonIndex, clickState, flags) {
  var event = $.CGEventCreateMouseEvent($(), type, $.CGPointMake(x, y), buttonIndex);
  if (clickState) $.CGEventSetIntegerValueField(event, 1, clickState);
  if (flags) $.CGEventSetFlags(event, flags);
  $.CGEventPost(HID_TAP, event);
}

function postKey(keyCode, flags) {
  var down = $.CGEventCreateKeyboardEvent($(), keyCode, true);
  $.CGEventSetFlags(down, flags || 0);
  $.CGEventPost(HID_TAP, down);
  delay(0.03);
  var up = $.CGEventCreateKeyboardEvent($(), keyCode, false);
  $.CGEventSetFlags(up, flags || 0);
  $.CGEventPost(HID_TAP, up);
}

function screens() {
  var list = $.NSScreen.screens;
  var count = list.count;
  var primaryHeight = count > 0 ? list.objectAtIndex(0).frame.size.height : 0;
  var out = [];
  for (var i = 0; i < count; i++) {
    var screen = list.objectAtIndex(i);
    var frame = screen.frame;
    out.push({
      x: Math.round(frame.origin.x),
      y: Math.round(primaryHeight - (frame.origin.y + frame.size.height)),
      width: Math.round(frame.size.width),
      height: Math.round(frame.size.height),
      scale: Number(screen.backingScaleFactor) || 1
    });
  }
  return out;
}

function screenInfo() {
  var all = screens();
  if (all.length === 0) throw new Error('No displays are attached.');
  var left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
  all.forEach(function (s) {
    left = Math.min(left, s.x); top = Math.min(top, s.y);
    right = Math.max(right, s.x + s.width); bottom = Math.max(bottom, s.y + s.height);
  });
  return { bounds: { x: left, y: top, width: right - left, height: bottom - top }, scale: all[0].scale, displays: all };
}

function cursor() {
  var point = $.CGEventGetLocation($.CGEventCreate($()));
  return { x: Math.round(point.x), y: Math.round(point.y) };
}

function frontPid() {
  return attempt(function () { return Number($.NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier); }, 0);
}

function listWindows() {
  var raw = ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo(1 | 16, 0))) || [];
  var front = frontPid();
  var foregroundAssigned = false;
  var out = [];
  raw.forEach(function (entry) {
    if (Number(entry.kCGWindowLayer) !== 0) return;
    var bounds = entry.kCGWindowBounds || {};
    var width = Math.round(Number(bounds.Width) || 0);
    var height = Math.round(Number(bounds.Height) || 0);
    if (width <= 1 || height <= 1) return;
    var pid = Number(entry.kCGWindowOwnerPID) || null;
    var owner = entry.kCGWindowOwnerName ? String(entry.kCGWindowOwnerName) : null;
    var title = entry.kCGWindowName ? String(entry.kCGWindowName) : '';
    var foreground = !foregroundAssigned && pid !== null && pid === front;
    if (foreground) foregroundAssigned = true;
    out.push({
      hwnd: Number(entry.kCGWindowNumber),
      pid: pid,
      processName: owner,
      title: title || owner || '',
      titleKnown: Boolean(title),
      bounds: { x: Math.round(Number(bounds.X) || 0), y: Math.round(Number(bounds.Y) || 0), width: width, height: height },
      foreground: foreground
    });
  });
  return out;
}

function focusWindow(p) {
  var app = $.NSRunningApplication.runningApplicationWithProcessIdentifier(p.pid);
  if (!app || app.isNil()) throw new Error('No running application for pid ' + p.pid);
  var activated = Boolean(app.activateWithOptions(2));
  var raised = false;
  if (p.title) {
    raised = attempt(function () {
      var process = Application('System Events').processes.whose({ unixId: p.pid })[0];
      var names = process.windows.name();
      for (var i = 0; i < names.length; i++) {
        if (names[i] === p.title) {
          process.windows[i].actions.byName('AXRaise').perform();
          return true;
        }
      }
      return false;
    }, false);
  }
  var front = 0;
  for (var attemptIndex = 0; attemptIndex < 10; attemptIndex++) {
    front = frontPid();
    if (front === p.pid) break;
    delay(0.1);
  }
  return { activated: activated, raised: raised, frontPid: front };
}

function click(p) {
  var button = BUTTONS[p.button] || BUTTONS.left;
  postMouse(EV.moved, p.x, p.y, 0, 0, p.flags);
  delay(0.08);
  for (var i = 1; i <= p.clickCount; i++) {
    postMouse(button.down, p.x, p.y, button.index, i, p.flags);
    delay(0.04);
    postMouse(button.up, p.x, p.y, button.index, i, p.flags);
    delay(0.08);
  }
  return {};
}

function move(p) {
  var pause = p.points.length > 0 ? p.durationMs / p.points.length / 1000 : 0;
  p.points.forEach(function (point) {
    postMouse(EV.moved, point.x, point.y, 0, 0, 0);
    if (pause > 0) delay(pause);
  });
  return {};
}

function drag(p) {
  var button = BUTTONS[p.button] || BUTTONS.left;
  var first = p.start;
  var last = p.points.length > 0 ? p.points[p.points.length - 1] : first;
  var pause = p.points.length > 0 ? p.durationMs / p.points.length / 1000 : 0;
  postMouse(EV.moved, first.x, first.y, 0, 0, 0);
  delay(0.08);
  postMouse(button.down, first.x, first.y, button.index, 1, 0);
  delay(0.05);
  try {
    p.points.forEach(function (point) {
      postMouse(button.dragged, point.x, point.y, button.index, 1, 0);
      delay(Math.max(pause, 0.005));
    });
    delay(0.05);
  } finally {
    postMouse(button.up, last.x, last.y, button.index, 1, 0);
  }
  return {};
}

function scrollEvent(vertical, horizontal) {
  try {
    ObjC.bindFunction('CGEventCreateScrollWheelEvent2', ['void *', ['void *', 'unsigned int', 'unsigned int', 'int', 'int', 'int']]);
    return $.CGEventCreateScrollWheelEvent2($(), 1, 2, vertical, horizontal, 0);
  } catch (error) {
    var event = $.CGEventCreate($());
    $.CGEventSetType(event, 22);
    $.CGEventSetIntegerValueField(event, 11, vertical);
    $.CGEventSetIntegerValueField(event, 12, horizontal);
    return event;
  }
}

function scroll(p) {
  if (p.hasPoint) {
    postMouse(EV.moved, p.x, p.y, 0, 0, 0);
    delay(0.05);
  }
  $.CGEventPost(HID_TAP, scrollEvent(p.linesY, p.linesX));
  return {};
}

function key(p) {
  postKey(p.keyCode, p.flags);
  return {};
}

function keystroke(p) {
  Application('System Events').keystroke(p.text);
  return {};
}

function permissions() {
  return {
    accessibility: attempt(function () { return Boolean($.AXIsProcessTrusted()); }, null),
    screenRecording: attempt(function () { return Boolean($.CGPreflightScreenCaptureAccess()); }, null)
  };
}

function status() {
  var info = attempt(screenInfo, null);
  var perms = permissions();
  return { screen: info, accessibility: perms.accessibility, screenRecording: perms.screenRecording };
}

function elements(p) {
  var deadline = Date.now() + 12000;
  var process = Application('System Events').processes.whose({ unixId: p.pid })[0];
  var windows = process.windows;
  var names = attempt(function () { return windows.name(); }, []);
  var roots = [];
  for (var i = 0; i < names.length; i++) {
    if (!p.title || String(names[i] || '').toLowerCase().indexOf(p.title.toLowerCase()) >= 0) roots.push(windows[i]);
  }
  if (roots.length === 0) return { error: 'NO_WINDOW', message: 'No accessible window matched the target.' };
  var wanted = {};
  var reverse = {};
  Object.keys(p.roleMap).forEach(function (canonical) {
    p.roleMap[canonical].forEach(function (role) { if (!reverse[role]) reverse[role] = canonical; });
  });
  (p.controlTypes || []).forEach(function (canonical) {
    (p.roleMap[canonical] || [canonical]).forEach(function (role) { wanted[role] = canonical; });
  });
  var filter = Object.keys(wanted).length > 0;
  var out = [];
  var truncated = false;
  var queue = roots.slice();
  while (queue.length > 0) {
    if (Date.now() > deadline) { truncated = true; break; }
    var children = queue.shift().uiElements;
    var roles = attempt(function () { return children.role(); }, []);
    if (roles.length === 0) continue;
    var titles = attempt(function () { return children.name(); }, []);
    var descriptions = attempt(function () { return children.description(); }, []);
    var positions = attempt(function () { return children.position(); }, []);
    var sizes = attempt(function () { return children.size(); }, []);
    for (var index = 0; index < roles.length; index++) {
      queue.push(children[index]);
      var role = String(roles[index] || '');
      var name = String(titles[index] || descriptions[index] || '');
      if (!name || (filter && !wanted[role])) continue;
      if (out.length >= p.max) { truncated = true; break; }
      var position = positions[index];
      var size = sizes[index];
      var bounds = position && size && size[0] > 0 && size[1] > 0
        ? { x: Math.round(position[0]), y: Math.round(position[1]), w: Math.round(size[0]), h: Math.round(size[1]) }
        : null;
      out.push({ name: name, controlType: wanted[role] || reverse[role] || role, automationId: '', bounds: bounds });
    }
    if (truncated) break;
  }
  return { count: out.length, truncated: truncated, elements: out };
}

var COMMANDS = {
  status: status, screen: screenInfo, cursor: cursor, listWindows: listWindows, focusWindow: focusWindow,
  click: click, move: move, drag: drag, scroll: scroll, key: key, keystroke: keystroke, elements: elements
};

function run(argv) {
  var command = COMMANDS[argv[0]];
  if (!command) throw new Error('Unknown command ' + argv[0]);
  return JSON.stringify(command(JSON.parse(argv[1] || '{}')));
}
`

interface MacScreenInfo {
  bounds: ComputerRect
  scale: number
}

type MacWindow = ComputerWindowInfo & { titleKnown?: boolean }

const ACCESSIBILITY_HINT =
  'Grant Accessibility access in System Settings → Privacy & Security → Accessibility to the app that runs the daemon (Terminal, iTerm, or Sepilot), then restart it.'
const SCREEN_RECORDING_HINT =
  'Grant Screen Recording access in System Settings → Privacy & Security → Screen & System Audio Recording to the app that runs the daemon, then restart it.'

export function createMacosBackend(): ComputerBackend {
  async function jxa<T>(command: string, params: unknown = {}, options: RunOptions = {}): Promise<T> {
    let stdout: string
    try {
      const result = await run(
        'osascript',
        ['-l', 'JavaScript', '-e', MAC_JXA_SCRIPT, command, JSON.stringify(params)],
        { timeoutMs: 20_000, ...options },
      )
      stdout = result.stdout
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      if (/not allowed assistive access|-1719|-25211|not authorized to send Apple events|-1743/i.test(message)) {
        throw new ComputerBackendError(`macOS denied the automation request. ${ACCESSIBILITY_HINT}`, 'PERMISSION_DENIED_PERMANENT')
      }
      throw error
    }
    return JSON.parse(stdout.trim()) as T
  }

  async function screenInfo(callOptions?: ComputerCallOptions): Promise<MacScreenInfo> {
    return jxa<MacScreenInfo>('screen', {}, { signal: callOptions?.signal })
  }

  async function listWindows(callOptions?: ComputerCallOptions): Promise<ComputerWindowInfo[]> {
    const windows = await jxa<MacWindow[]>('listWindows', {}, { signal: callOptions?.signal })
    return windows.map(({ titleKnown: _titleKnown, ...window }) => window)
  }

  async function resolveTarget(target: ComputerWindowTarget, callOptions?: ComputerCallOptions): Promise<ComputerWindowInfo> {
    const windows = await listWindows(callOptions)
    let match: ComputerWindowInfo | undefined
    if (target.hwnd) match = windows.find((window) => window.hwnd === target.hwnd)
    else if (target.pid) match = windows.find((window) => window.pid === target.pid)
    else if (target.title) {
      const needle = target.title.toLowerCase()
      match = windows.find(
        (window) =>
          window.title.toLowerCase().includes(needle) || (window.processName ?? '').toLowerCase().includes(needle),
      )
    }
    if (!match || match.pid === null) throw new ComputerBackendError('No matching window found', 'WINDOW_NOT_FOUND')
    return match
  }

  async function focusWindow(target: ComputerWindowTarget, callOptions?: ComputerCallOptions): Promise<ComputerFocusResult> {
    const window = await resolveTarget(target, callOptions)
    const result = await jxa<{ activated: boolean; raised: boolean; frontPid: number }>(
      'focusWindow',
      { pid: window.pid, title: window.title },
      { signal: callOptions?.signal },
    )
    const after = await listWindows(callOptions).catch(() => [])
    const foreground = after.find((entry) => entry.foreground)
    const focused = result.frontPid === window.pid
    return {
      hwnd: window.hwnd,
      pid: window.pid,
      processName: window.processName,
      title: window.title,
      focused,
      focusVerified: focused && (foreground ? foreground.hwnd === window.hwnd : false),
      foregroundHwnd: foreground?.hwnd ?? 0,
    }
  }

  async function capture(request: ComputerCaptureRequest, callOptions?: ComputerCallOptions): Promise<ComputerCaptureResult> {
    const info = await screenInfo(callOptions)
    const region = request.region ?? info.bounds
    const runOptions = { signal: callOptions?.signal, timeoutMs: 20_000 }
    try {
      await run(
        'screencapture',
        ['-x', '-t', 'png', '-R', `${region.x},${region.y},${region.width},${region.height}`, request.path],
        runOptions,
      )
    } catch (error) {
      throw new ComputerBackendError(
        `screencapture failed: ${error instanceof Error ? error.message : String(error)}. ${SCREEN_RECORDING_HINT}`,
        'PERMISSION_DENIED_PERMANENT',
      )
    }
    const target = fitWithin(region.width, region.height, request.maxEdge)
    if (info.scale !== 1 || target.width !== region.width || target.height !== region.height) {
      await run('sips', ['-z', String(target.height), String(target.width), request.path], runOptions)
    }
    return { width: target.width, height: target.height, region }
  }

  async function click(request: ComputerClickRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await jxa('click', { ...request, flags: macModifierFlags(request.modifiers) }, { signal: callOptions?.signal })
  }

  async function cursorPosition(callOptions?: ComputerCallOptions): Promise<{ x: number; y: number } | null> {
    return jxa<{ x: number; y: number }>('cursor', {}, { signal: callOptions?.signal }).catch(() => null)
  }

  async function moveMouse(request: ComputerMoveRequest, callOptions?: ComputerCallOptions): Promise<void> {
    const start = (await cursorPosition(callOptions)) ?? { x: request.x, y: request.y }
    const points = interpolatePath([start, { x: request.x, y: request.y }], request.steps)
    await jxa('move', { points, durationMs: request.durationMs }, {
      signal: callOptions?.signal,
      timeoutMs: request.durationMs + 20_000,
    })
  }

  async function drag(request: ComputerDragRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await jxa(
      'drag',
      {
        start: request.path[0],
        points: interpolatePath(request.path, request.steps),
        button: request.button,
        durationMs: request.durationMs,
      },
      { signal: callOptions?.signal, timeoutMs: request.durationMs + 20_000 },
    )
  }

  async function scroll(request: ComputerScrollRequest, callOptions?: ComputerCallOptions): Promise<void> {
    const lines = (delta: number): number => (delta === 0 ? 0 : Math.sign(delta) * Math.max(1, Math.round(Math.abs(delta) / 40)))
    await jxa(
      'scroll',
      {
        hasPoint: request.x !== undefined && request.y !== undefined,
        x: request.x ?? 0,
        y: request.y ?? 0,
        linesY: lines(request.deltaY),
        linesX: -lines(request.deltaX),
      },
      { signal: callOptions?.signal },
    )
  }

  async function pressKeys(chord: ComputerKeyChord, callOptions?: ComputerCallOptions): Promise<void> {
    const key = toMacKey(chord)
    if (!key) throw new ComputerBackendError(`Key '${chord.key}' is not supported on macOS.`, 'INVALID_INPUT_PERMANENT')
    await jxa('key', key, { signal: callOptions?.signal })
  }

  async function typeText(request: ComputerTypeRequest, callOptions?: ComputerCallOptions): Promise<ComputerTypeResult> {
    const paste = request.paste !== false
    if (!paste) {
      await jxa('keystroke', { text: request.text }, {
        signal: callOptions?.signal,
        timeoutMs: 20_000 + request.text.length * 30,
      })
      return { chars: request.text.length, paste: false, restoreClipboard: false, clipboardRestored: false }
    }
    const previous = request.restoreClipboard
      ? await run('pbpaste', [], { allowFailure: true, timeoutMs: 3000 }).then(
          (result) => (result.code === 0 ? result.stdout : null),
          () => null,
        )
      : null
    await run('pbcopy', [], { input: request.text, signal: callOptions?.signal })
    await sleep(80, callOptions?.signal)
    await pressKeys({ modifiers: ['meta'], key: 'v' }, callOptions)
    await sleep(150, callOptions?.signal)
    let clipboardRestored = false
    if (request.restoreClipboard) {
      clipboardRestored = await run('pbcopy', [], { input: previous ?? '' }).then(
        () => true,
        () => false,
      )
    }
    return { chars: request.text.length, paste: true, restoreClipboard: request.restoreClipboard, clipboardRestored }
  }

  async function launchApp(request: ComputerLaunchRequest, callOptions?: ComputerCallOptions): Promise<ComputerLaunchResult> {
    const role = request.app.trim().toLowerCase()
    if (FILE_MANAGER_ROLES.has(role)) {
      const path = request.path?.trim() || homedir()
      await run('open', [path], { signal: callOptions?.signal })
      return { app: request.app, executable: 'Finder', path, pid: null, started: true }
    }
    const name = APP_ROLE_NAMES[role] ?? request.app.trim()
    try {
      await run('open', ['-a', name], { signal: callOptions?.signal })
    } catch (error) {
      throw new ComputerBackendError(
        `No installed application named '${name}' could be opened: ${error instanceof Error ? error.message : String(error)}`,
        'APP_NOT_FOUND_PERMANENT',
      )
    }
    return { app: request.app, executable: name, path: null, pid: null, started: true }
  }

  async function listElements(request: ComputerElementsRequest, callOptions?: ComputerCallOptions): Promise<ComputerElementsResult> {
    const windows = await listWindows(callOptions)
    const { hwnd, pid, title } = request.target
    const window = hwnd
      ? windows.find((entry) => entry.hwnd === hwnd)
      : pid
        ? windows.find((entry) => entry.pid === pid)
        : title
          ? windows.find((entry) => entry.title.toLowerCase().includes(title.toLowerCase()))
          : windows.find((entry) => entry.foreground)
    if (!window || window.pid === null) throw new ComputerBackendError('No matching window found', 'WINDOW_NOT_FOUND')
    const result = await jxa<{
      error?: string
      message?: string
      count?: number
      truncated?: boolean
      elements?: ComputerElementsResult['elements']
    }>(
      'elements',
      {
        pid: window.pid,
        title: title ?? (hwnd ? window.title : ''),
        controlTypes: request.controlTypes,
        max: request.max,
        roleMap: MAC_AX_ROLE_MAP,
      },
      { signal: callOptions?.signal, timeoutMs: 25_000 },
    )
    if (result.error) {
      throw new ComputerBackendError(
        `${result.message ?? result.error} Use computer.observe when the accessibility tree is unavailable.`,
        'WINDOW_NOT_FOUND',
      )
    }
    return {
      hwnd: window.hwnd,
      pid: window.pid,
      controlTypes: request.controlTypes,
      count: result.count ?? 0,
      truncated: result.truncated === true,
      elements: result.elements ?? [],
    }
  }

  async function status(callOptions?: ComputerCallOptions): Promise<ComputerBackendStatus> {
    const unavailable = (reason: string, hint: string): ComputerCapabilityStatus => ({ available: false, reason, hint })
    if (!(await which('osascript'))) {
      const missing = unavailable('osascript is not available.', 'macOS ships osascript; check PATH for the daemon process.')
      return {
        platform: 'darwin',
        backend: 'macos-quartz',
        available: false,
        capabilities: { screenshot: missing, input: missing, windows: missing, elements: missing, clipboard: missing },
      }
    }
    let probe: { screen: MacScreenInfo | null; accessibility: boolean | null; screenRecording: boolean | null }
    try {
      probe = await jxa('status', {}, { signal: callOptions?.signal })
    } catch (error) {
      const failed = unavailable(
        `The automation helper could not start: ${error instanceof Error ? error.message : String(error)}`,
        'Run the daemon inside a logged-in macOS GUI session.',
      )
      return {
        platform: 'darwin',
        backend: 'macos-quartz',
        available: false,
        capabilities: { screenshot: failed, input: failed, windows: failed, elements: failed, clipboard: failed },
      }
    }
    const input: ComputerCapabilityStatus =
      probe.accessibility === false ? unavailable('Accessibility permission is not granted.', ACCESSIBILITY_HINT) : { available: true }
    const screenshot: ComputerCapabilityStatus =
      probe.screenRecording === false
        ? unavailable('Screen Recording permission is not granted.', SCREEN_RECORDING_HINT)
        : { available: true }
    return {
      platform: 'darwin',
      backend: 'macos-quartz',
      available: input.available && screenshot.available,
      capabilities: {
        screenshot,
        input,
        windows:
          probe.screenRecording === false
            ? { available: true, reason: 'Window titles are hidden until Screen Recording is granted.', hint: SCREEN_RECORDING_HINT }
            : { available: true },
        elements: input.available ? { available: true } : { ...input },
        clipboard: { available: true },
      },
      ...(probe.screen ? { screen: probe.screen.bounds, nativeScale: probe.screen.scale } : {}),
      details: { accessibility: probe.accessibility, screenRecording: probe.screenRecording },
    }
  }

  return {
    id: 'macos-quartz',
    status,
    screenBounds: async (callOptions) => (await screenInfo(callOptions)).bounds,
    cursorPosition,
    listWindows,
    focusWindow,
    launchApp,
    capture,
    click,
    moveMouse,
    drag,
    scroll,
    typeText,
    pressKeys,
    listElements,
  }
}
