/* ============================================================================
 * pg_cpjit — Dual-OS W^X Executable Slab Manager (macOS MAP_JIT & Linux mmap)
 * ============================================================================ */
#include "jit_mem.h"
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

#define CPJIT_SLAB_MIN_SIZE (64 * 1024)
#define CPJIT_SLAB_CACHE_MAX 4

/* Backend-local slab recycle cache eliminates per-query mmap/munmap syscalls! */
static CpJitSlab *slab_cache = NULL;
static int        slab_cache_count = 0;

/* -1 unknown; 1 = RWX mappings permitted (W^X toggles become no-ops); 0 = fallback */
static int rwx_state = -1;

void
cpjit_mem_init(CpJitMemPool *pool)
{
    pool->head = NULL;
}

static CpJitSlab *
alloc_new_slab(size_t min_bytes)
{
    if (min_bytes <= CPJIT_SLAB_MIN_SIZE && slab_cache != NULL)
    {
        CpJitSlab *slab = slab_cache;
        slab_cache = slab->next;
        slab_cache_count--;
        slab->used = 0;
        slab->next = NULL;
        return slab;
    }

    size_t sz = CPJIT_SLAB_MIN_SIZE;
    while (sz < min_bytes)
        sz <<= 1;

    int prot = PROT_READ | PROT_WRITE;
    int flags = MAP_PRIVATE | MAP_ANON;
#if defined(__APPLE__)
    prot |= PROT_EXEC;
    flags |= MAP_JIT;
#else
    /* On Linux, try a single RWX mapping so the W^X toggles become no-ops
     * (compile cost drops from ~3us of syscalls to a memcpy). If the kernel
     * or security policy forbids it, fall back to mprotect toggling. */
    if (rwx_state < 0)
    {
        void *t = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
        if (t != MAP_FAILED)
        {
            munmap(t, 4096);
            rwx_state = 1;
        }
        else
            rwx_state = 0;
    }
    if (rwx_state)
        prot |= PROT_EXEC;
#endif
    void *mem = mmap(NULL, sz, prot, flags, -1, 0);
    if (mem == MAP_FAILED)
        return NULL;


    CpJitSlab *slab = (CpJitSlab *) __builtin_malloc(sizeof(CpJitSlab));
    if (!slab)
    {
        munmap(mem, sz);
        return NULL;
    }
    slab->base = (uint8_t *) mem;
    slab->size = sz;
    slab->used = 0;
    slab->next = NULL;
    return slab;
}

uint8_t *
cpjit_mem_alloc(CpJitMemPool *pool, size_t nbytes)
{
    nbytes = (nbytes + 15) & ~(size_t) 15;
    if (pool->head && (pool->head->size - pool->head->used) >= nbytes)
    {
        uint8_t *p = pool->head->base + pool->head->used;
        pool->head->used += nbytes;
        return p;
    }
    CpJitSlab *slab = alloc_new_slab(nbytes);
    if (!slab)
        return NULL;
    slab->next = pool->head;
    pool->head = slab;
    slab->used = nbytes;
    return slab->base;
}

void
cpjit_mem_write_enable(uint8_t *ptr, size_t len)
{
#if defined(__APPLE__)
    (void) ptr;
    (void) len;
    pthread_jit_write_protect_np(0);
#else
    if (rwx_state > 0)
        return;                     /* slabs are mapped RWX; toggles are no-ops */
    long ps = sysconf(_SC_PAGESIZE);
    uintptr_t start = (uintptr_t) ptr & ~(uintptr_t) (ps - 1);
    uintptr_t end = ((uintptr_t) ptr + len + ps - 1) & ~(uintptr_t) (ps - 1);
    mprotect((void *) start, end - start, PROT_READ | PROT_WRITE);
#endif
}

void
cpjit_mem_exec_enable(uint8_t *ptr, size_t len)
{
#if defined(__APPLE__)
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(ptr, len);
#else
    if (rwx_state > 0)
        return;
    long ps = sysconf(_SC_PAGESIZE);
    uintptr_t start = (uintptr_t) ptr & ~(uintptr_t) (ps - 1);
    uintptr_t end = ((uintptr_t) ptr + len + ps - 1) & ~(uintptr_t) (ps - 1);
    mprotect((void *) start, end - start, PROT_READ | PROT_EXEC);
    __builtin___clear_cache((char *) ptr, (char *) (ptr + len));
#endif
}

void
cpjit_mem_free_all(CpJitMemPool *pool)
{
    CpJitSlab *cur = pool->head;
    while (cur)
    {
        CpJitSlab *next = cur->next;
        if (cur->size == CPJIT_SLAB_MIN_SIZE && slab_cache_count < CPJIT_SLAB_CACHE_MAX)
        {
            cur->used = 0;
            cur->next = slab_cache;
            slab_cache = cur;
            slab_cache_count++;
        }
        else
        {
            munmap(cur->base, cur->size);
            __builtin_free(cur);
        }
        cur = next;
    }
    pool->head = NULL;
}
