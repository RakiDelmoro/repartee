# syntax=docker/dockerfile:1

FROM oven/bun:1.4.5-slim AS app

WORKDIR /app
ENV NODE_ENV=production

COPY package.json bun.lock ./
RUN bun install --frozen-lockfile --production

COPY tsconfig.json ./
COPY src ./src
COPY web ./web
RUN bun run build

EXPOSE 3000
CMD ["bun", "run", "src/cli.ts", "serve"]
