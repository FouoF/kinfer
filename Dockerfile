FROM scratch
COPY ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY token-factory /usr/local/bin/token-factory
USER 1001:1001
ENTRYPOINT ["/usr/local/bin/token-factory"]
