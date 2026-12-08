"""Windowsで、OpenCV（DirectShow）のカメラ番号と USB の iSerialNumber を対応づける。

同じ型番のカメラを2台つなぐと名前もVID/PIDも同じなので、番号だけでは区別できず、
挿し直すと番号が入れ替わることもある。そこで次の順にたどる（追加のパッケージは不要）。

  1. DirectShow の映像入力デバイスを列挙する。OpenCV の CAP_DSHOW の番号はこの列挙順と同じ。
     各デバイスの DevicePath（例 \\\\?\\usb#vid_xxxx&pid_yyyy&mi_00#7&1a2b&0&0000#{...}）を得る。
  2. DevicePath から PnP のインスタンスIDを作る（USB\\VID_xxxx&PID_yyyy&MI_00\\7&1A2B&0&0000）。
  3. 複合デバイス（MI_xx がある＝映像と音声などが1台にまとまっている）なら親ノードへ上がる。
     親のIDの最後の部分（USB\\VID_xxxx&PID_yyyy\\<ここ>）が iSerialNumber。
     カメラがシリアル番号を持たないと Windows が "&" を含む番号を作るので、その場合は「なし」とする。
"""
from __future__ import annotations

import ctypes
from ctypes import POINTER, byref, c_ulong, c_ushort, c_void_p, c_wchar_p, wintypes
import re
import sys

CLSID_SystemDeviceEnum = "{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"
CLSID_VideoInputDeviceCategory = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"
IID_ICreateDevEnum = "{29840822-5B84-11D0-BD3B-00A0C911CE86}"
IID_IPropertyBag = "{55272A00-42CB-11CE-8135-00AA004BB851}"
VT_BSTR = 8


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]


class VARIANT(ctypes.Structure):
    # 64bit Windows の VARIANT は 24 バイト（vt＋予約3語＋16バイトの共用体）
    _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                ("value", c_void_p), ("extra", c_void_p)]


def _guid(text):
    g = GUID()
    ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(text), byref(g))
    return g


def _method(ptr, index, *argtypes):
    """COM のインターフェイスポインタ ptr の vtable から index 番目の関数を取り出す。"""
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, *argtypes)
    fn = proto(vtbl[index])
    return lambda *args: fn(ptr, *args)


def _release(ptr):
    if ptr:
        _method(ptr, 2)()


def _read_property(bag, name):
    var = VARIANT()
    hr = _method(bag, 3, c_wchar_p, POINTER(VARIANT), c_void_p)(name, byref(var), None)
    if hr != 0 or var.vt != VT_BSTR or not var.value:
        return None
    try:
        return ctypes.wstring_at(var.value)
    finally:
        ctypes.windll.oleaut32.VariantClear(byref(var))


def directshow_video_devices():
    """[(DirectShow番号, 名前, DevicePath)]。番号は OpenCV の CAP_DSHOW の番号と同じ順。"""
    if sys.platform != "win32":
        raise OSError("Windows専用です")
    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED。既に初期化済みでも続行
    devices = []
    dev_enum, enum_moniker = c_void_p(), c_void_p()
    try:
        hr = ole32.CoCreateInstance(byref(_guid(CLSID_SystemDeviceEnum)), None, 1,
                                    byref(_guid(IID_ICreateDevEnum)), byref(dev_enum))
        if hr != 0:
            raise OSError(f"DirectShow の列挙を開始できません (0x{hr & 0xFFFFFFFF:08X})")
        hr = _method(dev_enum, 3, POINTER(GUID), POINTER(c_void_p), wintypes.DWORD)(
            byref(_guid(CLSID_VideoInputDeviceCategory)), byref(enum_moniker), 0)
        if hr != 0 or not enum_moniker:  # S_FALSE(1) = カメラなし
            return devices
        next_fn = _method(enum_moniker, 3, c_ulong, POINTER(c_void_p), POINTER(c_ulong))
        index = 0
        while True:
            moniker, fetched = c_void_p(), c_ulong()
            if next_fn(1, byref(moniker), byref(fetched)) != 0 or fetched.value == 0:
                break
            bag = c_void_p()
            try:
                # IMoniker::BindToStorage は vtable の9番目
                hr = _method(moniker, 9, c_void_p, c_void_p, POINTER(GUID), POINTER(c_void_p))(
                    None, None, byref(_guid(IID_IPropertyBag)), byref(bag))
                if hr == 0:
                    devices.append((index, _read_property(bag, "FriendlyName"), _read_property(bag, "DevicePath")))
                else:
                    devices.append((index, None, None))
            finally:
                _release(bag); _release(moniker)
            index += 1
    finally:
        _release(enum_moniker); _release(dev_enum)
        if hr_init in (0, 1):
            ole32.CoUninitialize()
    return devices


def instance_id_from_path(device_path):
    r"""\\?\usb#vid_1234&pid_5678&mi_00#7&1a2b&0&0000#{guid}\global → USB\VID_1234&PID_5678&MI_00\7&1A2B&0&0000"""
    if not device_path:
        return None
    m = re.match(r"^\\\\\?\\(.+?)#\{[0-9a-fA-F-]+\}", device_path)
    if not m:
        return None
    return m.group(1).replace("#", "\\").upper()


def _cm():
    cm = ctypes.windll.cfgmgr32
    cm.CM_Locate_DevNodeW.argtypes = [POINTER(wintypes.DWORD), c_wchar_p, c_ulong]
    cm.CM_Get_Parent.argtypes = [POINTER(wintypes.DWORD), wintypes.DWORD, c_ulong]
    cm.CM_Get_Device_IDW.argtypes = [wintypes.DWORD, c_wchar_p, c_ulong, c_ulong]
    return cm


def parent_instance_id(instance_id):
    cm = _cm()
    node, parent = wintypes.DWORD(), wintypes.DWORD()
    if cm.CM_Locate_DevNodeW(byref(node), instance_id, 0) != 0:
        return None
    if cm.CM_Get_Parent(byref(parent), node, 0) != 0:
        return None
    buf = ctypes.create_unicode_buffer(512)
    if cm.CM_Get_Device_IDW(parent, buf, 512, 0) != 0:
        return None
    return buf.value


def usb_identity(instance_id):
    """(USBデバイスのインスタンスID, VID, PID, シリアル番号 or None)"""
    if not instance_id:
        return None, None, None, None
    usb = instance_id
    parts = instance_id.split("\\")
    if len(parts) >= 3 and "&MI_" in parts[1].upper():
        usb = parent_instance_id(instance_id) or instance_id
    parts = usb.split("\\")
    m = re.search(r"VID_([0-9A-F]{4})&PID_([0-9A-F]{4})", usb, re.I)
    vid, pid = (m.group(1).upper(), m.group(2).upper()) if m else (None, None)
    serial = parts[-1] if len(parts) >= 3 and parts[0].upper() == "USB" and "&" not in parts[-1] else None
    return usb, vid, pid, serial


def usb_controller(instance_id, max_depth=12):
    """親をたどって最初に出てくる PCI デバイス（＝USBホストコントローラー）のインスタンスID。"""
    current = instance_id
    for _ in range(max_depth):
        current = parent_instance_id(current) if current else None
        if not current:
            return None
        if current.upper().startswith("PCI\\"):
            return current
    return None


def list_video_devices():
    out = []
    for index, name, path in directshow_video_devices():
        inst = instance_id_from_path(path)
        usb, vid, pid, serial = usb_identity(inst)
        out.append(dict(index=index, name=name, device_path=path, instance_id=inst, usb_instance_id=usb,
                        vid=vid, pid=pid, serial=serial, usb_controller=usb_controller(usb) if usb else None))
    return out


def find_by_serial(serial, devices=None):
    devices = list_video_devices() if devices is None else devices
    hits = [d for d in devices if d["serial"] and d["serial"].upper() == str(serial).upper()]
    if not hits:
        known = ", ".join(f"{d['index']}:{d['serial']}" for d in devices) or "カメラなし"
        raise LookupError(f"シリアル番号 {serial} のカメラが見つかりません（見つかったもの {known}）")
    if len(hits) > 1:
        raise LookupError(f"シリアル番号 {serial} のカメラが複数あります: {[d['index'] for d in hits]}")
    return hits[0]
