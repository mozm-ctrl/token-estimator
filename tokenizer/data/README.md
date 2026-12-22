Compact tiktoken vocabularies, generated from the official `.tiktoken` files
(as shipped in github.com/pkoukk/tiktoken-go-loader):

    go run ./tokenizer/internal/gen <path>/o200k_base.tiktoken tokenizer/data/o200k_base.bin
    go run ./tokenizer/internal/gen <path>/cl100k_base.tiktoken tokenizer/data/cl100k_base.bin
