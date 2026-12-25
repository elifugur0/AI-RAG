# bekleme ekranına adım bildirme ve durdurma
import threading

progress = threading.local()


class Stopped(Exception):
    pass


def setProgress(callback, stopEvent=None):
    progress.callback = callback
    progress.stopEvent = stopEvent


# bekleme ekranına hangi adımda olduğumuzu gönder
def report(step, **data):
    stopEvent = getattr(progress, "stopEvent", None)
    if stopEvent is not None and stopEvent.is_set():
        raise Stopped()

    callback = getattr(progress, "callback", None)
    if callback:
        event = {"step": step}
        event.update(data)
        try:
            callback(event)
        except Exception:
            pass
