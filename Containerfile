# Build
FROM rust:alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

# Runtime
FROM alpine:3.20
RUN adduser -D -H -u 10001 app && mkdir -p /config
COPY --from=build /src/target/release/mini-balancer /usr/local/bin/mini-balancer
USER app
EXPOSE 8080
ENTRYPOINT ["mini-balancer"]
CMD ["--config", "/config/config.toml"]
