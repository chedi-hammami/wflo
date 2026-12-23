CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -pthread -Wall -Wextra -Wpedantic -Wconversion -Wshadow -ffp-contract=off
SRC       = src/main.cpp src/wake_graph.hpp src/solvers.hpp

wflo: $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

san: $(SRC)
	$(CXX) -O1 -g -std=c++20 -pthread -fsanitize=address,undefined -fno-sanitize-recover=undefined -o wflo_san src/main.cpp

test: wflo
	./wflo selftest && ./wflo refcheck tests/reference_jensen.csv

clean:
	rm -f wflo wflo_san wflo_tsan
.PHONY: san test clean
