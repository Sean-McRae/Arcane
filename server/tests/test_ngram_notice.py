from server import __main__ as startup


def test_ngram_gpu_warning_when_explicitly_zero():
    expected = ('WARNING: the n-gram table uses GPU memory because ARCANE_PLE_HOST=0. '
                'This can leave too little memory for the model and its sessions. '
                'Remove ARCANE_PLE_HOST=0 (or set it to 1) before you start the server to keep the table on the host.')
    assert startup.ngram_notice({}) is None
    assert startup.ngram_notice({'ARCANE_PLE_HOST': '0'}) == expected
    assert startup.ngram_notice({'ARCANE_PLE_HOST': '1'}) is None
