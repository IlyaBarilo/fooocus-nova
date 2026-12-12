import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.classic.windows_asyncio import fix_proactor_connection_reset


@unittest.skipUnless(
    sys.platform == "win32" and sys.version_info[:3] == (3, 10, 11),
    "Requires the Windows runtime bundled with Fooocus Nova",
)
class WindowsAsyncioTests(unittest.TestCase):
    def setUp(self):
        from asyncio.proactor_events import _ProactorBasePipeTransport

        original = _ProactorBasePipeTransport._call_connection_lost
        self.addCleanup(setattr, _ProactorBasePipeTransport, "_call_connection_lost", original)
        fix_proactor_connection_reset()
        self.close_connection = _ProactorBasePipeTransport._call_connection_lost

        self.sock = Mock()
        self.server = Mock()
        self.transport = SimpleNamespace(
            _sock=self.sock,
            _server=self.server,
            _protocol=Mock(),
            _called_connection_lost=False,
        )

    def test_reset_during_socket_shutdown_finishes_cleanup(self):
        self.sock.shutdown.side_effect = ConnectionResetError(0, "Connection reset", None, 10054)

        self.close_connection(self.transport, None)
        self.close_connection(self.transport, None)

        self.transport._protocol.connection_lost.assert_called_once_with(None)
        self.sock.close.assert_called_once()
        self.server._detach.assert_called_once()
        self.assertIsNone(self.transport._sock)
        self.assertIsNone(self.transport._server)
        self.assertTrue(self.transport._called_connection_lost)

    def test_reset_in_protocol_callback_is_reported(self):
        reset = ConnectionResetError(0, "Connection reset", None, 10054)
        self.transport._protocol.connection_lost.side_effect = reset

        with self.assertRaises(ConnectionResetError) as failure:
            self.close_connection(self.transport, None)

        self.assertIs(failure.exception, reset)
        self.assertTrue(self.transport._called_connection_lost)

    def test_protocol_error_is_reported_when_shutdown_also_resets(self):
        self.transport._protocol.connection_lost.side_effect = RuntimeError("Protocol error")
        self.sock.shutdown.side_effect = ConnectionResetError(0, "Connection reset", None, 10054)

        with self.assertRaisesRegex(RuntimeError, "Protocol error"):
            self.close_connection(self.transport, None)

        self.assertTrue(self.transport._called_connection_lost)
