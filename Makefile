CC ?= cc
PYTHON ?= python3
TEX ?= xelatex

.PHONY: all reproduce pdf clean

all: reproduce pdf

reproduce:
	@chmod +x reproduce.sh
	@./reproduce.sh

pdf:
	@cd paper && $(TEX) -interaction=nonstopmode main.tex && $(TEX) -interaction=nonstopmode main.tex
	@cp paper/main.pdf paper/causal-set-gravity-lambda.pdf

clean:
	@rm -rf bin/*.o bin/* paper/*.aux paper/*.log paper/*.out paper/*.toc
