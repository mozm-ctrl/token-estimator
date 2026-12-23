// Command token-estimator runs the token estimation HTTP service.
//
//	token-estimator [-addr :8000] [-proxy https://gateway.example.com [-proxy-addr :8001] [-proxy-log proxy-compare.jsonl]]
//
// The listen address can also be set with the ADDR or PORT environment variable.
// With -proxy (or PROXY_UPSTREAM), a second listener forwards every request to
// that gateway unchanged and logs the local estimate next to the real usage.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"token-estimator/server"
)

func main() {
	defaultAddr := ":8000"
	if v := os.Getenv("ADDR"); v != "" {
		defaultAddr = v
	} else if v := os.Getenv("PORT"); v != "" {
		defaultAddr = ":" + v
	}
	addr := flag.String("addr", defaultAddr, "listen address")
	upstream := flag.String("proxy", os.Getenv("PROXY_UPSTREAM"), "gateway base URL; enables the comparison proxy")
	proxyAddr := flag.String("proxy-addr", ":8001", "comparison proxy listen address")
	proxyDump := flag.String("proxy-dump", "", "save each model-call request body to this directory (debugging)")
	proxyLog := flag.String("proxy-log", "proxy-compare.jsonl", "append comparisons to this JSON-lines file (\"\" = off)")
	flag.Parse()

	ctx, cancelProxy := context.WithCancel(context.Background())
	defer cancelProxy()
	if *upstream != "" {
		jsonl, err := server.OpenProxyLog(*proxyLog)
		if err != nil {
			log.Fatal(err)
		}
		p, err := server.NewProxy(*upstream, os.Stdout, jsonl)
		if err != nil {
			log.Fatal(err)
		}
		if *proxyDump != "" {
			if err := os.MkdirAll(*proxyDump, 0o700); err != nil {
				log.Fatal(err)
			}
			p.DumpDir = *proxyDump
		}
		go func() {
			if err := server.RunProxy(ctx, *proxyAddr, p); err != nil {
				log.Fatal(err)
			}
		}()
	}

	srv := &http.Server{
		Addr:              *addr,
		Handler:           server.New(nil),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		log.Printf("token-estimator %s listening on %s", server.Version, *addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	<-stop
	cancelProxy()
	sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(sctx)
}
