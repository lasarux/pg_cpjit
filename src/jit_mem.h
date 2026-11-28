#ifndef PG_CPJIT_MEM_H
#define PG_CPJIT_MEM_H

#include <stddef.h>
#include <stdint.h>

typedef struct CpJitSlab
{
    uint8_t          *base;
    size_t            size;
    size_t            used;
    struct CpJitSlab *next;
} CpJitSlab;

typedef struct CpJitMemPool
{
    CpJitSlab *head;
} CpJitMemPool;

void     cpjit_mem_init(CpJitMemPool *pool);
uint8_t *cpjit_mem_alloc(CpJitMemPool *pool, size_t nbytes);
void     cpjit_mem_write_enable(uint8_t *ptr, size_t len);
void     cpjit_mem_exec_enable(uint8_t *ptr, size_t len);
void     cpjit_mem_free_all(CpJitMemPool *pool);

#endif /* PG_CPJIT_MEM_H */
