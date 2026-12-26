class LinkError(Exception):
    """Diagnostic safe to display, with no credentials or device responses."""


ERROR_HINTS = {
    "AesKeyRequiredError": "设备要求提供授权密钥，请检查本地配置",
    "AesKeyRejectedError": "设备未接受密钥，请核对绑定设备与授权文件",
    "LocalSignalingPortError": "本地信令端口不可达，请检查热点和设备 IP",
    "RobotBusyError": "设备忙，请检查其他控制程序或 App 是否占用连接",
    "NoSdpAnswerError": "未收到设备应答，请检查热点与设备 IP",
    "DataChannelTimeoutError": "数据通道超时，请检查设备连接",
    "TimeoutError": "请求超时，请检查设备和网络状态",
    "ConnectionRefusedError": "设备拒绝连接，请检查地址和设备服务",
    "JSONDecodeError": "设备应答格式无效",
}


def describe_error(error):
    # Do not log raw third-party responses, URLs, credential values or tracebacks.
    if isinstance(error, LinkError):
        return str(error)
    name = type(error).__name__
    code = getattr(error, "winerror", None) or getattr(error, "errno", None)
    reason = ERROR_HINTS.get(name, "请检查设备、网络和授权状态")
    return f"{name}" + (f"（系统错误 {code}）" if isinstance(code, int) else "") + f" · {reason}"
