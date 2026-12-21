"""Run the standalone CLI with Python socket/network access actively denied.

This is an interpreter audit test, not an OS firewall or physical NIC test.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import socket
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.runtime import ROOT, configure_runtime


def main():
    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', type=Path, default=ROOT / 'logs' / 'offline_proof.json')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    blocked = []

    def audit(event, arguments):
        if event in ('socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'):
            blocked.append(event)
            raise PermissionError('Offline verification: Python network access denied')

    sys.addaudithook(audit)
    self_test_blocked = False
    try:
        with socket.socket() as probe:
            probe.connect(('127.0.0.1', 9))
    except PermissionError:
        self_test_blocked = True
    blocked.clear()
    code = 0
    started = datetime.now().isoformat()
    try:
        if not self_test_blocked:
            raise RuntimeError('Network-denial guard failed its self-test')
        if not args.self_test:
            from scripts.cli import main as transcribe
            arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
            if not arguments:
                raise ValueError('Provide CLI arguments after --')
            code = transcribe(arguments)
    except Exception as error:
        code = 1
        print(repr(error), file=sys.stderr)
    finally:
        args.proof.parent.mkdir(parents=True, exist_ok=True)
        args.proof.write_text(json.dumps({'guard_self_test_blocked': self_test_blocked,
                                         'transcription_network_attempts': blocked,
                                         'exit_code': code, 'started_at': started,
                                         'finished_at': datetime.now().isoformat(),
                                         'scope': 'Python network audit events denied; no OS adapter/firewall changes',
                                         'entrypoint': 'standalone scripts.cli; no Hermes imports or service calls',
                                         'python_executable': sys.executable,
                                         'python_prefix': sys.prefix,
                                         'loaded_hermes_modules': [name for name in sys.modules if name == 'hermes' or name.startswith(('hermes.', 'hermes_tools'))]}, indent=2), encoding='utf-8')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
