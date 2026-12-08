CXX   ?= g++
STD   := -std=c++20
WARN  := -Wall -Wextra -Wpedantic -Werror
INC   := -Iinclude
BUILD ?= build
SRC   := src/plan.cpp

.PHONY: all test test-asan demo clean
all: $(BUILD)/bg_demo $(BUILD)/bg_tests

$(BUILD):
	mkdir -p $@

$(BUILD)/bg_demo: $(SRC) src/demo_main.cpp include/bg/plan.hpp | $(BUILD)
	$(CXX) $(STD) -O2 $(WARN) $(INC) $(SRC) src/demo_main.cpp -o $@

$(BUILD)/bg_tests: $(SRC) tests/test_plan.cpp include/bg/plan.hpp | $(BUILD)
	$(CXX) $(STD) -O2 $(WARN) $(INC) $(SRC) tests/test_plan.cpp -o $@

$(BUILD)/bg_tests_asan: $(SRC) tests/test_plan.cpp include/bg/plan.hpp | $(BUILD)
	$(CXX) $(STD) -O1 -g $(WARN) $(INC) -fsanitize=address,undefined -fno-sanitize-recover=undefined $(SRC) tests/test_plan.cpp -o $@

test: $(BUILD)/bg_tests
	./$(BUILD)/bg_tests

test-asan: $(BUILD)/bg_tests_asan
	./$(BUILD)/bg_tests_asan

demo: $(BUILD)/bg_demo
	./$(BUILD)/bg_demo

clean:
	rm -rf $(BUILD)
