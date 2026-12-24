CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra
NAME = firecrew

.PHONY: all
all: $(NAME)

$(NAME): $(NAME).cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

.PHONY: clean
clean:
	$(RM) $(NAME)
