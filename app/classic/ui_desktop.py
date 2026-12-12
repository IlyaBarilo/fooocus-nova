"""Limit Windows desktop controls to the local UI and reconnect after a restart."""

from collections.abc import Mapping
from urllib.parse import urlsplit


LOCAL_ADDRESSES = ('127.0.0.1', '::1', 'localhost')


def local_request(request):
    if not request.client or request.client.host not in LOCAL_ADDRESSES:
        return False
    address = urlsplit(str(request.url))
    headers = request.headers
    origin = headers.get('origin') if isinstance(headers, Mapping) else getattr(headers, 'origin', None)
    scheme = {'ws': 'http', 'wss': 'https'}.get(address.scheme, address.scheme)
    return address.hostname in LOCAL_ADDRESSES and (not origin or origin == f'{scheme}://{address.netloc}')


FOLLOW = """(signal) => {
    if (!signal) return;
    const [action, marker] = signal.split(':');
    const selector = action === 'update' ? '#app-update-status' : '#desktop-status';
    const status = document.querySelector(selector + ' .prose') ?? document.querySelector(selector);
    const configUrl = new URL('config', window.location.href);
    const deadline = Date.now() + (action === 'update' ? 240000 : 100000);
    let disconnected = false;
    async function check() {
        try {
            const response = await fetch(configUrl, {cache: 'no-store', signal: AbortSignal.timeout(2000)});
            if (response.status === 401 && disconnected && action !== 'shutdown') {
                window.location.reload();
                return;
            }
            if (response.ok && action !== 'shutdown') {
                const config = await response.json();
                if (config.title?.startsWith('Fooocus Nova') &&
                    !config.components?.some(c => c.props?.elem_id === marker)) {
                    window.location.reload();
                    return;
                }
            }
        } catch {
            disconnected = true;
            if (action === 'shutdown' && status) {
                status.textContent = 'Fooocus Nova выключен. Для запуска откройте Fooocus-Nova.bat.';
                return;
            }
        }
        if (Date.now() < deadline) window.setTimeout(check, 750);
        else if (status) status.textContent = 'Fooocus Nova не ответил. Проверьте окно консоли.';
    }
    window.setTimeout(check, 750);
}"""
