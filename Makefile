.PHONY: test install restart logs

test:
	python3 -m unittest -v test_jbproxy

install:
	./install.sh

restart:
	launchctl kickstart -k gui/$$(id -u)/ai.opencode.jb-proxy

logs:
	tail -f "$${OPENCODE_JB_HOME:-$$HOME/.local/share/opencode-jb-proxy}/proxy.log"
