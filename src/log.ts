type Level = "debug" | "info" | "warn" | "error";

function line(level: Level, name: string, message: string): string {
  return `${new Date().toISOString()} ${level.toUpperCase()} ${name}: ${message}`;
}

export interface Logger {
  debug(message: string, ...args: unknown[]): void;
  info(message: string, ...args: unknown[]): void;
  warn(message: string, ...args: unknown[]): void;
  error(message: string, ...args: unknown[]): void;
}

export function logger(name: string): Logger {
  const emit = (level: Level, message: string, args: unknown[]) => {
    const suffix = args.length
      ? " " +
        args
          .map((arg) =>
            arg instanceof Error ? (arg.stack ?? arg.message) : String(arg),
          )
          .join(" ")
      : "";
    const text = line(level, name, message + suffix);
    if (level === "error" || level === "warn") console.error(text);
    else console.log(text);
  };
  return {
    debug: (message, ...args) => {
      if (process.env.REPARTEE_LOG_DEBUG) emit("debug", message, args);
    },
    info: (message, ...args) => emit("info", message, args),
    warn: (message, ...args) => emit("warn", message, args),
    error: (message, ...args) => emit("error", message, args),
  };
}
