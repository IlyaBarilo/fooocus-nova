import sys


def fix_proactor_connection_reset():
    if sys.platform != "win32" or sys.version_info[:3] != (3, 10, 11):
        return

    from asyncio import proactor_events

    transport_type = proactor_events._ProactorBasePipeTransport
    close_connection = transport_type._call_connection_lost
    if close_connection.__module__ != proactor_events.__name__:
        return

    def _call_connection_lost(transport, exc):
        try:
            return close_connection(transport, exc)
        except ConnectionResetError as error:
            # In CPython 3.10.11, line 165 is shutdown() after the protocol callback.
            frame = error.__traceback__.tb_next
            if (
                getattr(error, "winerror", None) != 10054
                or frame.tb_frame.f_code is not close_connection.__code__
                or frame.tb_lineno != 165
            ):
                raise

            # The peer already reset the socket. Finish the interrupted cleanup.
            transport._sock.close()
            transport._sock = None
            if transport._server is not None:
                transport._server._detach()
                transport._server = None
            transport._called_connection_lost = True
            protocol_error = error.__context__
        if protocol_error is not None:
            raise protocol_error

    transport_type._call_connection_lost = _call_connection_lost
