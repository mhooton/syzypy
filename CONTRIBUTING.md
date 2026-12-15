# Contributing

Bug reports, questions and suggestions are welcome as
[issues](https://github.com/mhooton/syzypy/issues). For a bug, please include a
short example that shows it and the output of `syzypy.__version__`.

To change the code, open a pull request against `main`. Larger changes are best
discussed in an issue first, because the interface is still moving.

To set up and run the tests:

```bash
pip install -e ".[test]"
python -m pytest -q
```

A change to the model or the fit needs a test that checks the numbers, against
`batman` or against simulated data with a known answer.
