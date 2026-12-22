from __future__ import annotations

import secrets_filter


def test_detected_secret_type_none_for_clean_file(tmp_path, write_file):
    p = write_file(tmp_path, "clean.py", "def foo():\n    return 1\n")
    with secrets_filter.secret_scan_session():
        assert secrets_filter.detected_secret_type(p) is None


def test_detected_secret_type_flags_aws_key(tmp_path, write_file):
    p = write_file(tmp_path, "bad.py", 'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n')
    with secrets_filter.secret_scan_session():
        secret_type = secrets_filter.detected_secret_type(p)
    assert secret_type is not None
    assert "AWS" in secret_type


def test_detected_secret_type_flags_private_key_block(tmp_path, write_file):
    p = write_file(tmp_path, "id_rsa.py", "KEY = '''\n-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBA...\n-----END RSA PRIVATE KEY-----\n'''\n")
    with secrets_filter.secret_scan_session():
        secret_type = secrets_filter.detected_secret_type(p)
    assert secret_type is not None


def test_bare_public_ip_not_flagged(tmp_path, write_file):
    # IPPublicDetector is deliberately disabled - a bare public IP isn't a credential, and
    # left enabled would drop a whole file from the index for something this mundane
    p = write_file(tmp_path, "config.py", 'DNS_SERVER = "8.8.8.8"\n')
    with secrets_filter.secret_scan_session():
        assert secrets_filter.detected_secret_type(p) is None


def test_hex_revision_hash_not_flagged(tmp_path, write_file):
    # HexHighEntropyString is deliberately disabled - measured on a real production
    # codebase, it was responsible for 183/200 false positives, all alembic migration
    # revision hashes like this one
    p = write_file(
        tmp_path, "migration.py", "revision = '8f3a1c9b2e4d'\ndown_revision = '0a7e5b6c1f29'\n"
    )
    with secrets_filter.secret_scan_session():
        assert secrets_filter.detected_secret_type(p) is None


def test_base64_entropy_constant_not_flagged(tmp_path, write_file):
    # Base64HighEntropyString is deliberately disabled - same production-codebase
    # measurement found it flagging high-entropy constant names/vendored data-URIs,
    # never an actual secret
    p = write_file(
        tmp_path, "const.py", '_RAISE_EXCEPTION_VALUE = "xK9mQp2vZ7tLn4wR8sB3cF6hJ1yU5eA0"\n'
    )
    with secrets_filter.secret_scan_session():
        assert secrets_filter.detected_secret_type(p) is None
