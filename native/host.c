#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

static const OrtApi *api;
static OrtEnv *env;
static OrtSession *session;
static OrtMemoryInfo *memory;
static void check(OrtStatus *error)
{
    if (error) {
        fprintf(stderr, "%s\n", api->GetErrorMessage(error));
        exit(1);
    }
}

void openPitch(const char *path)
{
    api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) exit(1);
    OrtSessionOptions *opts;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "schlurpee", &env));
    check(api->CreateSessionOptions(&opts));
    check(api->SetIntraOpNumThreads(opts, 2));
    check(api->CreateSession(env, path, opts, &session));
    api->ReleaseSessionOptions(opts);
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
}

void pitchWindow(float *audio, float *notes, float *onsets)
{
    int64_t dims[] = {1,43844,1};
    const char *input = "serving_default_input_2:0";
    const char *outputs[] = {"StatefulPartitionedCall:1","StatefulPartitionedCall:2"};
    OrtValue *x, *out[2] = {0};
    check(api->CreateTensorWithDataAsOrtValue(memory,audio,43844*sizeof(float),dims,3,
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&x));
    check(api->Run(session,NULL,&input,(const OrtValue *const *)&x,1,outputs,2,out));
    for (int i=0;i<2;++i) {
        OrtTensorTypeAndShapeInfo *shape;
        ONNXTensorElementDataType type;
        size_t rank;
        check(api->GetTensorTypeAndShape(out[i],&shape));
        check(api->GetTensorElementType(shape,&type));
        check(api->GetDimensionsCount(shape,&rank));
        if (rank!=3 || type!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) exit(1);
        check(api->GetDimensions(shape,dims,3));
        if (dims[0]!=1 || dims[1]!=172 || dims[2]!=88) exit(1);
        void *data;
        check(api->GetTensorMutableData(out[i],&data));
        memcpy(i?onsets:notes,data,172*88*sizeof(float));
        api->ReleaseTensorTypeAndShapeInfo(shape);
        api->ReleaseValue(out[i]);
    }
    api->ReleaseValue(x);
}

static FILE *stream;
static pid_t decoder;
void decodeFile(const char *path)
{
    int fd[2];
    if (pipe(fd) || (decoder=fork())<0) exit(1);
    if (!decoder) {
        close(fd[0]);
        if (dup2(fd[1],1)<0) _exit(1);
        close(fd[1]);
        execlp("ffmpeg","ffmpeg","-nostdin","-v","error","-i",path,"-ac","1","-ar","22050","-f","f32le","-",NULL);
        _exit(127);
    }
    close(fd[1]);
    stream=fdopen(fd[0],"rb");
    if (!stream) exit(1);
}
int32_t readSamples(float *x,int32_t offset,int32_t count)
{
    size_t n=fread(x+offset,sizeof(float),count,stream);
    if (ferror(stream)) exit(1);
    return n;
}
int32_t finishAudio(void)
{
    int status;
    fclose(stream);
    return waitpid(decoder,&status,0)==decoder && status==0 ? 0 : 1;
}
static int32_t *events;
static size_t used, capacity;
static int csv;
void midiByte(int32_t value) { if (putchar(value)==EOF) exit(1); }
void writeTrack(int32_t *,int32_t);
static int compareEvent(const void *a,const void *b)
{
    const int32_t *x=a,*y=b;
    if (x[0]!=y[0]) return x[0]-y[0];
    if (x[2]!=y[2]) return x[2]-y[2];
    return x[1]-y[1];
}
void emitNote(double start,double end,int32_t pitch,int32_t velocity)
{
    if (!csv) {
        if (used==capacity) {
            if (capacity>=134217728) exit(1);
            capacity=capacity?capacity*2:1024;
            events=realloc(events,3*capacity*sizeof(int32_t));
            if (!events) exit(1);
        }
        int32_t pair[]={start*86+0.5,pitch,velocity,end*86+0.5,pitch,0};
        memcpy(events+used*3,pair,sizeof(pair));
        used+=2;
        return;
    }
    printf("%.3f,%.3f,%d,%d\n",start,end,pitch,velocity);
}
void csvHeader(void) { csv=1; puts("start,end,pitch,velocity"); }
int32_t sameArg(const char *a,const char *b) { return !strcmp(a,b); }
int32_t nativeCommand(int32_t,const char*,const char*,const char*,const char*,float*,float*,float*,int32_t*,float*);
int main(int argc,char **argv)
{
    static float audio[43844],notes[172*88],onsets[172*88],sums[88];
    static int32_t state[176];
    int result=nativeCommand(argc,argc>1?argv[1]:"",argc>2?argv[2]:"",argc>3?argv[3]:"",argc>4?argv[4]:"",
                             audio,notes,onsets,state,sums);
    if (result==2) fprintf(stderr,"usage: schlurpee transcribe INPUT MODEL.bin PREFIX\n       schlurpee midi INPUT MODEL.onnx > raw.mid or notes INPUT MODEL.onnx > notes.csv\n");
    if (!result && !csv) {
        if (used) qsort(events,used,3*sizeof(int32_t),compareEvent);
        writeTrack(events,used);
    }
    free(events);
    if (session) {
        api->ReleaseMemoryInfo(memory);
        api->ReleaseSession(session);
        api->ReleaseEnv(env);
    }
    return result || fflush(stdout) ? (result?result:1) : 0;
}

int32_t transcribeFile(const char *path,const char *model,const char *output)
{
    execlp("whisper-cli","whisper-cli","-m",model,"-f",path,"-l","auto",
           "-bs","5","-otxt","-osrt","-oj","-of",output,NULL);
    perror("whisper-cli");
    return 1;
}
