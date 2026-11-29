def portable(function):
    """Mark a function whose source may be sent to a remote interpreter.

    This declaration does not validate the function. The direct-backend tests
    verify portability without adding import-time or transport overhead.
    """
    function.__kkrunner_portable__ = True
    # @depends_on may be applied before or after @portable.
    function.__dict__.setdefault("__source_dependencies__", ())
    return function


def depends_on(*functions):
    """Declare function sources needed when this function is delivered remotely.

    Dependencies must be top-level functions, referenced by their own names.
    Local execution is unchanged. Source delivery validates the complete graph
    and rejects undeclared globals rather than copying a module namespace.
    """
    def decorate(function):
        function.__source_dependencies__ = tuple(functions)
        return function
    return decorate
