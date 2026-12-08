// repartee-asr-host — resident speech-to-text process.
//
// transcribe-cli loads the 2.4 GB Cohere Transcribe GGUF, transcribes, and
// exits, so every recording pays the load again (11-18 s measured). This host
// loads the model once and then serves jobs from stdin, so the load is paid
// once per process instead of once per recording.
//
// CPU only, on purpose: the GPU belongs to the language models, and a resident
// 2.3 GB of ASR weights on the GPU would compete with in-flight queries.
//
// Protocol
//   argv:    --model <gguf> [--language <iso>] [--threads <n>]
//   stdout:  one JSON object per line, flushed after every line
//              {"event":"ready","load_ms":<f>}
//              {"file":"<path>","text":"<str>","error":<str|null>}
//              {"event":"done","encode_ms":<f>,"decode_ms":<f>,"mel_ms":<f>}
//              {"event":"error","error":"<str>"}      (job-level fault)
//   stdin:   one job per line: <list-file>
//            list file: one "<path> <n_samples>" per line, path to a raw
//            float32 little-endian mono 16 kHz PCM file.
//
// A job-level fault (out of memory, backend error) is reported and the host
// keeps serving: the model is still loaded and the next job may succeed.

#include "transcribe.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_UTTERANCES 4096
#define LINE_BYTES 8192

static void log_sink(transcribe_log_level level, const char * msg, void * userdata) {
    (void) userdata;
    // INFO/DEBUG carry per-block load chatter and ggml's device dump; only
    // surface what an operator can act on.
    if (level == TRANSCRIBE_LOG_LEVEL_WARN || level == TRANSCRIBE_LOG_LEVEL_ERROR) {
        fprintf(stderr, "asr-host: %s\n", msg ? msg : "");
    }
}

static void print_json_string(const char * text) {
    putchar('"');
    for (const unsigned char * p = (const unsigned char *) text; *p; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout);  break;
            case '\r': fputs("\\r", stdout);  break;
            case '\t': fputs("\\t", stdout);  break;
            default:
                if (*p < 0x20) {
                    printf("\\u%04x", *p);
                } else {
                    putchar((int) *p);
                }
        }
    }
    putchar('"');
}

// The worker matches on this substring to fail a truncated transcript, so it
// must stay byte-identical to what transcribe-cli reports.
static const char * utterance_error(transcribe_status st) {
    switch (st) {
        case TRANSCRIBE_OK:
            return NULL;
        case TRANSCRIBE_ERR_OUTPUT_REPETITION:
            return "output repetition: decode stopped when the output began repeating itself";
        case TRANSCRIBE_ERR_OUTPUT_TRUNCATED:
            return "output truncated: decode stopped at the context budget";
        default:
            return transcribe_status_string((int) st);
    }
}

static float * read_pcm(const char * path, int n_samples) {
    if (n_samples <= 0) {
        return NULL;
    }
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    float * pcm = (float *) malloc((size_t) n_samples * sizeof(float));
    if (!pcm) {
        fclose(f);
        return NULL;
    }
    const size_t got = fread(pcm, sizeof(float), (size_t) n_samples, f);
    fclose(f);
    if (got != (size_t) n_samples) {
        free(pcm);
        return NULL;
    }
    return pcm;
}

static void emit_error(const char * message) {
    fputs("{\"event\":\"error\",\"error\":", stdout);
    print_json_string(message);
    fputs("}\n", stdout);
    fflush(stdout);
}

static int run_job(struct transcribe_session * session,
                   const char *              language,
                   const char *              style,
                   const char *              list_path) {
    FILE * list = fopen(list_path, "r");
    if (!list) {
        emit_error("cannot open job list");
        return 0;
    }

    static char   paths[MAX_UTTERANCES][LINE_BYTES];
    static int    counts[MAX_UTTERANCES];
    float **      pcm       = (float **) calloc(MAX_UTTERANCES, sizeof(float *));
    int           n         = 0;
    char          line[LINE_BYTES];

    while (n < MAX_UTTERANCES && fgets(line, sizeof(line), list)) {
        char path[LINE_BYTES];
        int  samples = 0;
        if (sscanf(line, "%8191s %d", path, &samples) != 2) {
            continue;
        }
        float * audio = read_pcm(path, samples);
        if (!audio) {
            emit_error("cannot read PCM for an utterance");
            for (int i = 0; i < n; ++i) free(pcm[i]);
            free(pcm);
            fclose(list);
            return 0;
        }
        snprintf(paths[n], sizeof(paths[n]), "%s", path);
        counts[n] = samples;
        pcm[n]    = audio;
        n += 1;
    }
    fclose(list);

    if (n == 0) {
        emit_error("job list is empty");
        free(pcm);
        return 0;
    }

    struct transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = language;
    // Word timestamps are what make a chunk's start_s/end_s real data instead
    // of an interpolation over character offsets.
    rp.timestamps = TRANSCRIBE_TIMESTAMPS_WORD;
    if (style && strcmp(style, "clean") == 0) {
        rp.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
    } else if (style && strcmp(style, "verbatim") == 0) {
        rp.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM;
    }

    const transcribe_status st =
        transcribe_run_batch(session, (const float * const *) pcm, counts, n, &rp);

    if (st != TRANSCRIBE_OK && st != TRANSCRIBE_ERR_ABORTED) {
        // A whole-batch fault: no per-utterance status is meaningful.
        char detail[512];
        snprintf(detail, sizeof(detail), "%s", transcribe_status_string((int) st));
        emit_error(detail);
    } else {
        for (int i = 0; i < n; ++i) {
            const char * text  = transcribe_batch_full_text(session, i);
            const char * error = utterance_error(transcribe_batch_status(session, i));
            fputs("{\"file\":", stdout);
            print_json_string(paths[i]);
            fputs(",\"text\":", stdout);
            print_json_string(text ? text : "");
            fputs(",\"error\":", stdout);
            if (error) {
                print_json_string(error);
            } else {
                fputs("null", stdout);
            }
            // Word timings, when the model produced them. A model that does
            // not support them reports zero words and the field is empty, so
            // the worker must treat it as optional.
            fputs(",\"words\":[", stdout);
            const int n_words = transcribe_batch_n_words(session, i);
            for (int j = 0; j < n_words; ++j) {
                struct transcribe_word w;
                transcribe_word_init(&w);
                if (transcribe_batch_get_word(session, i, j, &w) != TRANSCRIBE_OK) {
                    continue;
                }
                if (j > 0) {
                    putchar(',');
                }
                printf("{\"t0\":%lld,\"t1\":%lld,\"text\":", (long long) w.t0_ms, (long long) w.t1_ms);
                print_json_string(w.text ? w.text : "");
                putchar('}');
            }
            fputs("]}\n", stdout);
        }
        struct transcribe_timings t;
        transcribe_timings_init(&t);
        if (transcribe_get_timings(session, &t) == TRANSCRIBE_OK) {
            printf("{\"event\":\"done\",\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"decode_ms\":%.2f}\n",
                   (double) t.mel_ms, (double) t.encode_ms, (double) t.decode_ms);
        } else {
            fputs("{\"event\":\"done\",\"mel_ms\":0,\"encode_ms\":0,\"decode_ms\":0}\n", stdout);
        }
        fflush(stdout);
    }

    for (int i = 0; i < n; ++i) {
        free(pcm[i]);
    }
    free(pcm);
    return 1;
}

int main(int argc, char ** argv) {
    const char * model_path = NULL;
    const char * language   = "en";
    const char * style      = NULL;
    int          threads    = 0;
    // CPU by default: the GPU belongs to the language models, so a recording
    // being transcribed never competes with an in-flight query.
    transcribe_backend_request backend = TRANSCRIBE_BACKEND_CPU;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--language") == 0 && i + 1 < argc) {
            language = argv[++i];
        } else if (strcmp(argv[i], "--style") == 0 && i + 1 < argc) {
            style = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char * name = argv[++i];
            if (strcmp(name, "cuda") == 0) {
                backend = TRANSCRIBE_BACKEND_CUDA;
            } else if (strcmp(name, "cpu") == 0) {
                backend = TRANSCRIBE_BACKEND_CPU;
            } else if (strcmp(name, "auto") == 0) {
                backend = TRANSCRIBE_BACKEND_AUTO;
            } else {
                fprintf(stderr, "error: unknown backend '%s' (want cpu, cuda, or auto)\n", name);
                return 2;
            }
        } else {
            fprintf(stderr, "usage: %s --model <gguf> [--language <iso>] [--style verbatim|clean] [--threads <n>] [--backend cpu|cuda|auto]\n", argv[0]);
            return 2;
        }
    }
    if (!model_path) {
        fprintf(stderr, "error: --model is required\n");
        return 2;
    }

    transcribe_log_set(log_sink, NULL);

    struct transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend = backend;
    // mmap keeps the F16 weights file-backed and converts them per access on
    // the CPU path, which measured ~4x slower per decode than copying once.
    mp.no_mmap = true;

    struct transcribe_model * model = NULL;
    transcribe_status st = transcribe_model_load_file(model_path, &mp, &model);
    if (st != TRANSCRIBE_OK) {
        fprintf(stderr, "error: model load failed: %s\n", transcribe_status_string((int) st));
        return 1;
    }

    struct transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads = threads;

    struct transcribe_session * session = NULL;
    st = transcribe_session_init(model, &sp, &session);
    if (st != TRANSCRIBE_OK) {
        fprintf(stderr, "error: session init failed: %s\n", transcribe_status_string((int) st));
        transcribe_model_free(model);
        return 1;
    }

    struct transcribe_timings t;
    transcribe_timings_init(&t);
    double load_ms = 0.0;
    if (transcribe_get_timings(session, &t) == TRANSCRIBE_OK) {
        load_ms = (double) t.load_ms;
    }
    printf("{\"event\":\"ready\",\"load_ms\":%.2f}\n", load_ms);
    fflush(stdout);

    char job[LINE_BYTES];
    while (fgets(job, sizeof(job), stdin)) {
        size_t len = strlen(job);
        while (len > 0 && (job[len - 1] == '\n' || job[len - 1] == '\r')) {
            job[--len] = '\0';
        }
        if (len == 0) {
            continue;
        }
        run_job(session, language, style, job);
    }

    transcribe_session_free(session);
    transcribe_model_free(model);
    return 0;
}
