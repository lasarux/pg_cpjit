SELECT sum(l_extendedprice * l_discount * (1.0 + l_quantity)),
       sum(l_extendedprice * (1.0 - l_discount)),
       count(*) FROM bench_lineitem;
