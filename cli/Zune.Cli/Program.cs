using System.Reflection;

const string VersionFallback = "0.1.0";

var version = Assembly.GetExecutingAssembly()
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
    .InformationalVersion?
    .Split('+')[0] ?? VersionFallback;

if (args.Length == 0)
{
    PrintHelp();
    return;
}

switch (args[0].ToLowerInvariant())
{
    case "help":
    case "--help":
    case "-h":
        PrintHelp();
        break;

    case "version":
    case "--version":
    case "-v":
        Console.WriteLine($"Zune CLI {version}");
        break;

    case "model":
        if (args.Length > 1 && args[1].Equals("info", StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine("Zune model");
            Console.WriteLine("Status: no model is configured");
            Console.WriteLine("The model runtime is not connected to the CLI yet.");
        }
        else
        {
            Console.Error.WriteLine("Usage: zune model info");
            Environment.ExitCode = 2;
        }
        break;

    case "chat":
        Console.WriteLine("Zune chat is not available yet.");
        Console.WriteLine("The CLI foundation is installed, but no inference runtime is connected.");
        break;

    default:
        Console.Error.WriteLine($"Unknown command: {args[0]}");
        Console.Error.WriteLine("Run 'zune --help' to see available commands.");
        Environment.ExitCode = 2;
        break;
}

static void PrintHelp()
{
    Console.WriteLine("""
        Zune - open-source AI assistant

        Usage:
          zune [command]

        Commands:
          chat          Start a conversation (runtime coming soon)
          model info    Show model/runtime status
          version       Show version information
          help          Show this help

        Options:
          -h, --help      Show help
          -v, --version   Show version
        """);
}
