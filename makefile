.PHONY: install test doc doc-pdf

install:
	sage -pip install --upgrade .

test:
	sage -t certlin/

doc:
	cd docs && make html

doc-pdf:
	cd docs && make latexpdf
