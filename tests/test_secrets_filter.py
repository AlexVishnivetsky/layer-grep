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
