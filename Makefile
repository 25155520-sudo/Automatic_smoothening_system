CXX      = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -Iinclude
TARGET   = pedal_ai

all: $(TARGET)

$(TARGET): main.cpp include/*.hpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

run: all
	./$(TARGET)

plots: run
	python3 plot.py

clean:
	rm -f $(TARGET) data/*.csv plots/*.png

.PHONY: all run plots clean
