CC = gcc
CFLAGS = -O3 -Wall -Wextra -Werror -std=c99
LDFLAGS = -lm

all: test_cbf_parity

cbf_shield.o: cbf_shield.c cbf_shield.h
	$(CC) $(CFLAGS) -c cbf_shield.c -o cbf_shield.o

test_cbf_parity: cbf_shield.o test_cbf_parity.c cbf_shield.h
	$(CC) $(CFLAGS) cbf_shield.o test_cbf_parity.c -o test_cbf_parity $(LDFLAGS)

size: cbf_shield.o
	size cbf_shield.o

clean:
	rm -f cbf_shield.o test_cbf_parity

.PHONY: all size clean
