Gzip-compressed compact tiktoken vocabularies (only the two the service uses),
generated from the official `.tiktoken` files (the same files shipped in
github.com/pkoukk/tiktoken-go-loader, which is only a test dependency):

    go run ./tokenizer/internal/gen <path>/o200k_base.tiktoken tokenizer/data/o200k_base.bin.gz
    go run ./tokenizer/internal/gen <path>/cl100k_base.tiktoken tokenizer/data/cl100k_base.bin.gz
