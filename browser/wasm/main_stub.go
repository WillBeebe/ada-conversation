//go:build !js || !wasm

package main

import (
	"fmt"
	"os"

	"github.com/WillBeebe/ada-conversation/browser"
)

func main() {
	fmt.Fprintf(os.Stderr, "ada-conversation/browser/wasm (%s): compile with GOOS=js GOARCH=wasm go build ./browser/wasm\n", browser.ProtocolVersion)
}
