from enum import auto


def patch_napari_symbols() -> None:
    """Adds CROSS_LINES ('++') to napari.layers.points._points_constants."""
    import napari.layers.points._points_constants as pts_const
    import napari.layers.points._points_utils as pts_utils
    import napari.layers.points.points as pts_module
    from napari.utils.misc import StringEnum

    class Symbol(StringEnum):
        """Valid symbol/marker types for the Points layer."""

        ARROW = auto()
        CLOBBER = auto()
        CROSS = auto()
        DIAMOND = auto()
        DISC = auto()
        HBAR = auto()
        RING = auto()
        SQUARE = auto()
        STAR = auto()
        TAILED_ARROW = auto()
        TRIANGLE_DOWN = auto()
        TRIANGLE_UP = auto()
        VBAR = auto()
        X = auto()
        CROSS_LINES = auto()

    SYMBOL_ALIAS = {
        ">": Symbol.ARROW,
        "+": Symbol.CROSS,
        "o": Symbol.DISC,
        "-": Symbol.HBAR,
        "s": Symbol.SQUARE,
        "*": Symbol.STAR,
        "->": Symbol.TAILED_ARROW,
        "v": Symbol.TRIANGLE_DOWN,
        "^": Symbol.TRIANGLE_UP,
        "|": Symbol.VBAR,
        "++": Symbol.CROSS_LINES,
    }

    SYMBOL_DICT: dict[str | Symbol, Symbol] = {x: x for x in Symbol}
    SYMBOL_DICT.update({str(x): x for x in Symbol})
    SYMBOL_DICT.update(SYMBOL_ALIAS)

    pts_const.Symbol = Symbol
    pts_const.SYMBOL_ALIAS = SYMBOL_ALIAS

    pts_utils.Symbol = Symbol
    pts_utils.SYMBOL_ALIAS = SYMBOL_ALIAS
    pts_utils.SYMBOL_DICT = SYMBOL_DICT

    pts_module.Symbol = Symbol
