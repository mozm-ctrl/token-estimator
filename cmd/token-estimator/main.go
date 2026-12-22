// Command token-estimator runs the token estimation HTTP service.
//
//	token-estimator [-addr :8000]
//
// The listen address can also be set with the ADDR or PORT environment variable.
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

	"token-estimator/estimator"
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
	flag.Parse()

	estimator.WarmUp()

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
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}
