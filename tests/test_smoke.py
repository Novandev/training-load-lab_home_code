"""M01 Prompt 3 — prove the install works.

The only thing this proves is that the packaging works: the project
installs and pytest can find the package. Proving that NOW, on an
empty-ish package, means that when pytest breaks in two weeks we'll
know it's real code that broke and not the plumbing.
"""


def test_package_exists_and_imports():
    import tll

    assert tll is not None
    assert hasattr(tll, "__doc__")
